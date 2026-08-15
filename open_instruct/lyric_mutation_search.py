"""Hybrid search helpers for controlled lyric mutation.

The training path teaches a model to emit one structured mutation. This module
adds an outer search loop that can explore several mutation strategies, score
them with rule-based critics, and keep the strongest candidate.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Callable

from open_instruct.lyric_mutation import (
    DEFAULT_OPERATORS,
    OPERATOR_SPECS,
    LyricMutationRequest,
    MutationOperator,
)

RenderCandidate = Callable[[LyricMutationRequest, "MutationGenome"], dict[str, Any]]

MAX_OUTPUT_BARS = 6
MAX_WORDS_PER_BAR = 14
BOILERPLATE_PHRASES = ("as an ai", "i cannot", "i can't help", "here is", "here are")
STOPWORDS = {
    "about",
    "after",
    "again",
    "against",
    "because",
    "before",
    "between",
    "could",
    "every",
    "from",
    "have",
    "into",
    "kept",
    "still",
    "that",
    "their",
    "there",
    "they",
    "this",
    "under",
    "while",
    "with",
    "would",
}


@dataclass(frozen=True)
class MutationGenome:
    """A search-space encoding for one lyric mutation strategy."""

    operators: tuple[MutationOperator, ...]
    output_bars: int
    span_start: int
    span_end: int
    mutation_depth: int = 2
    mutation_rate: float = 0.35
    novelty: float = 0.5
    rhyme_density: float = 0.5
    persona_strength: float = 0.0
    temperature: float = 0.0


@dataclass(frozen=True)
class LyricMutationScore:
    overall: float
    format_score: float
    meaning_score: float
    style_score: float
    novelty_score: float
    critic_scores: dict[str, float]
    failures: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class SearchCandidate:
    genome: MutationGenome
    payload: dict[str, Any]
    score: LyricMutationScore
    minimax_value: float
    generation: int
    pruned_critics: bool = False


@dataclass(frozen=True)
class SearchConfig:
    population_size: int = 12
    generations: int = 4
    elite_count: int = 3
    mutation_depth: int = 2
    mutation_rate: float = 0.35
    candidate_budget: int = 60
    seed: int = 42
    minimax_depth: int = 1
    early_stop_margin: float = 0.08


@dataclass(frozen=True)
class SearchResult:
    best: SearchCandidate
    generations: list[dict[str, Any]]
    evaluated_candidates: int
    pruned_candidates: int
    config: SearchConfig


def genetic_minimax_search(
    request: LyricMutationRequest,
    render_candidate: RenderCandidate,
    config: SearchConfig | None = None,
) -> SearchResult:
    """Run GA search with recursive mutation and minimax-style critic scoring."""

    if config is None:
        config = SearchConfig()
    rng = random.Random(config.seed)
    population = initialize_population(request, config, rng)
    best_candidate: SearchCandidate | None = None
    history: list[dict[str, Any]] = []
    evaluated_candidates = 0
    pruned_candidates = 0

    for generation in range(config.generations):
        scored: list[SearchCandidate] = []
        ordered_population = sorted(population, key=optimistic_genome_bound, reverse=True)
        alpha = best_candidate.minimax_value if best_candidate else -1.0

        for genome in ordered_population:
            if evaluated_candidates >= config.candidate_budget:
                break
            optimistic_bound = optimistic_genome_bound(genome)
            if best_candidate and optimistic_bound + config.early_stop_margin < best_candidate.minimax_value:
                pruned_candidates += 1
                continue

            payload = render_candidate(request, genome)
            score = score_payload(request, payload)
            minimax_value, pruned_critics = minimax_critic_value(score, alpha=alpha, beta=1.0)
            candidate = SearchCandidate(
                genome=genome,
                payload=payload,
                score=score,
                minimax_value=minimax_value,
                generation=generation,
                pruned_critics=pruned_critics,
            )
            scored.append(candidate)
            evaluated_candidates += 1
            if best_candidate is None or candidate.minimax_value > best_candidate.minimax_value:
                best_candidate = candidate
                alpha = candidate.minimax_value

        if not scored:
            break

        scored.sort(key=lambda candidate: candidate.minimax_value, reverse=True)
        history.append(
            {
                "generation": generation,
                "best_score": round(scored[0].minimax_value, 4),
                "best_overall": round(scored[0].score.overall, 4),
                "population": len(scored),
                "pruned_candidates": pruned_candidates,
            }
        )
        if evaluated_candidates >= config.candidate_budget:
            break
        population = next_generation(scored, request, config, rng)

    if best_candidate is None:
        raise ValueError("hybrid search did not evaluate any candidates")

    return SearchResult(
        best=best_candidate,
        generations=history,
        evaluated_candidates=evaluated_candidates,
        pruned_candidates=pruned_candidates,
        config=config,
    )


def initialize_population(
    request: LyricMutationRequest,
    config: SearchConfig,
    rng: random.Random,
) -> list[MutationGenome]:
    controls = request.controls
    available_operators = tuple(controls.operators or DEFAULT_OPERATORS)
    output_bars = max(1, min(MAX_OUTPUT_BARS, int(controls.output_bars)))
    input_bar_count = max(1, len(request.input_bars))
    population = [
        MutationGenome(
            operators=available_operators[: min(3, len(available_operators))],
            output_bars=output_bars,
            span_start=0,
            span_end=min(1, input_bar_count - 1),
            mutation_depth=config.mutation_depth,
            mutation_rate=config.mutation_rate,
            novelty=level_to_float(controls.novelty, default=0.5),
            rhyme_density=level_to_float(controls.rhyme_density, default=0.5),
            persona_strength=0.45 if controls.persona else 0.0,
        )
    ]

    while len(population) < config.population_size:
        operator_count = rng.randint(1, max(1, min(4, len(available_operators))))
        operators = tuple(rng.sample(list(available_operators), operator_count))
        start = rng.randrange(input_bar_count)
        span_width = rng.randrange(1, min(2, input_bar_count - start) + 1)
        population.append(
            MutationGenome(
                operators=operators,
                output_bars=output_bars,
                span_start=start,
                span_end=start + span_width - 1,
                mutation_depth=config.mutation_depth,
                mutation_rate=clamp(config.mutation_rate + rng.uniform(-0.12, 0.12)),
                novelty=clamp(level_to_float(controls.novelty, default=0.5) + rng.uniform(-0.2, 0.2)),
                rhyme_density=clamp(level_to_float(controls.rhyme_density, default=0.5) + rng.uniform(-0.2, 0.2)),
                persona_strength=clamp((0.45 if controls.persona else 0.0) + rng.uniform(-0.15, 0.2)),
                temperature=clamp(rng.uniform(0.0, 0.9)),
            )
        )
    return population


def next_generation(
    scored: list[SearchCandidate],
    request: LyricMutationRequest,
    config: SearchConfig,
    rng: random.Random,
) -> list[MutationGenome]:
    elites = [candidate.genome for candidate in scored[: max(1, config.elite_count)]]
    parents = [candidate.genome for candidate in scored[: max(2, min(len(scored), config.elite_count * 2))]]
    next_population = list(elites)
    while len(next_population) < config.population_size:
        parent_a, parent_b = rng.sample(parents, 2) if len(parents) > 1 else (parents[0], parents[0])
        child = crossover_genomes(parent_a, parent_b, rng)
        child = recursive_mutate_genome(child, request, rng, depth=child.mutation_depth)
        next_population.append(child)
    return next_population


def crossover_genomes(parent_a: MutationGenome, parent_b: MutationGenome, rng: random.Random) -> MutationGenome:
    operators = parent_a.operators if rng.random() < 0.5 else parent_b.operators
    return MutationGenome(
        operators=operators,
        output_bars=parent_a.output_bars,
        span_start=parent_a.span_start if rng.random() < 0.5 else parent_b.span_start,
        span_end=parent_a.span_end if rng.random() < 0.5 else parent_b.span_end,
        mutation_depth=max(parent_a.mutation_depth, parent_b.mutation_depth),
        mutation_rate=(parent_a.mutation_rate + parent_b.mutation_rate) / 2,
        novelty=(parent_a.novelty + parent_b.novelty) / 2,
        rhyme_density=(parent_a.rhyme_density + parent_b.rhyme_density) / 2,
        persona_strength=(parent_a.persona_strength + parent_b.persona_strength) / 2,
        temperature=(parent_a.temperature + parent_b.temperature) / 2,
    )


def recursive_mutate_genome(
    genome: MutationGenome,
    request: LyricMutationRequest,
    rng: random.Random,
    depth: int,
) -> MutationGenome:
    """Mutate a genome, then optionally recurse into a deeper local variant."""

    if depth <= 0:
        return genome

    available_operators = tuple(request.controls.operators or DEFAULT_OPERATORS)
    operator_list = list(genome.operators)
    input_bar_count = max(1, len(request.input_bars))
    span_start = genome.span_start
    span_end = genome.span_end
    novelty = genome.novelty
    rhyme_density = genome.rhyme_density
    persona_strength = genome.persona_strength
    mutation_rate = genome.mutation_rate

    if rng.random() < mutation_rate and available_operators:
        action = rng.choice(["add_operator", "drop_operator", "shuffle_operator", "span", "novelty", "rhyme"])
        if action == "add_operator":
            choices = [operator for operator in available_operators if operator not in operator_list]
            if choices:
                operator_list.append(rng.choice(choices))
        elif action == "drop_operator" and len(operator_list) > 1:
            operator_list.pop(rng.randrange(len(operator_list)))
        elif action == "shuffle_operator" and len(operator_list) > 1:
            rng.shuffle(operator_list)
        elif action == "span":
            span_start = rng.randrange(input_bar_count)
            span_width = rng.randrange(1, min(2, input_bar_count - span_start) + 1)
            span_end = min(input_bar_count - 1, span_start + span_width - 1)
        elif action == "novelty":
            novelty = clamp(novelty + rng.uniform(-0.18, 0.18))
        elif action == "rhyme":
            rhyme_density = clamp(rhyme_density + rng.uniform(-0.18, 0.18))

    mutated = MutationGenome(
        operators=tuple(operator_list[:4]) or genome.operators,
        output_bars=genome.output_bars,
        span_start=min(span_start, span_end),
        span_end=max(span_start, span_end),
        mutation_depth=genome.mutation_depth,
        mutation_rate=clamp(mutation_rate * rng.uniform(0.85, 1.12)),
        novelty=novelty,
        rhyme_density=rhyme_density,
        persona_strength=persona_strength,
        temperature=clamp(genome.temperature + rng.uniform(-0.1, 0.1)),
    )

    if rng.random() < mutation_rate * 0.7:
        return recursive_mutate_genome(mutated, request, rng, depth=depth - 1)
    return mutated


def score_payload(request: LyricMutationRequest, payload: dict[str, Any]) -> LyricMutationScore:
    failures: list[str] = []
    input_bars = request.input_bars
    controls = request.controls
    mutated_bars = payload.get("mutated_bars")
    mutation_plan = payload.get("mutation_plan")
    selected_spans = payload.get("selected_spans")

    format_score = 1.0
    if not is_non_empty_string_list(mutated_bars):
        failures.append("invalid_mutated_bars")
        mutated_bars = []
        format_score -= 0.5
    if len(mutated_bars) != controls.output_bars:
        failures.append("wrong_output_bar_count")
        format_score -= 0.2
    if not valid_spans(selected_spans, len(input_bars)):
        failures.append("invalid_selected_spans")
        format_score -= 0.15
    if not isinstance(mutation_plan, list) or not mutation_plan:
        failures.append("invalid_mutation_plan")
        mutation_plan = []
        format_score -= 0.15
    allowed_operators = set(controls.operators or DEFAULT_OPERATORS)
    for operator in mutation_plan:
        if operator not in OPERATOR_SPECS:
            failures.append("unknown_operator")
            format_score -= 0.1
        elif operator not in allowed_operators:
            failures.append("disallowed_operator")
            format_score -= 0.08
    format_score = clamp(format_score)

    seed_text = "\n".join(input_bars)
    seed_words = set(normalize_words(seed_text))
    output_words = [word for bar in mutated_bars for word in normalize_words(bar)]
    concept_words = {word for word in seed_words if len(word) > 3 and word not in STOPWORDS}
    concept_overlap = len(concept_words & set(output_words)) / max(len(concept_words), 1)
    phrase_copy = phrase_copy_ratio(mutated_bars, seed_text)
    lexical_copy = sum(1 for word in output_words if word in seed_words) / max(len(output_words), 1)

    meaning_score = clamp((concept_overlap * 1.25) - max(0.0, phrase_copy - 0.15))
    novelty_score = clamp(1.0 - phrase_copy - max(0.0, lexical_copy - 0.55))
    style_score = style_quality_score(mutated_bars, controls.persona)

    if mutated_bars and has_duplicate_or_boilerplate_bars(mutated_bars):
        failures.append("duplicate_or_boilerplate")
        style_score = min(style_score, 0.35)
    if persona_overused(mutated_bars, controls.persona):
        failures.append("persona_overused")
        style_score = min(style_score, 0.55)

    copy_score = clamp(1.0 - phrase_copy - max(0.0, lexical_copy - 0.45))
    overall = clamp(
        0.28 * format_score
        + 0.28 * meaning_score
        + 0.22 * style_score
        + 0.14 * novelty_score
        + 0.08 * copy_score
    )
    critic_scores = {
        "format": format_score,
        "meaning": meaning_score,
        "style": style_score,
        "copy": copy_score,
    }
    return LyricMutationScore(
        overall=overall,
        format_score=format_score,
        meaning_score=meaning_score,
        style_score=style_score,
        novelty_score=novelty_score,
        critic_scores=critic_scores,
        failures=tuple(sorted(set(failures))),
    )


def minimax_critic_value(score: LyricMutationScore, alpha: float, beta: float) -> tuple[float, bool]:
    """Treat critics as the minimizing player and use alpha-beta cutoffs."""

    worst_case = 1.0
    pruned = False
    for _critic, critic_score in sorted(score.critic_scores.items(), key=lambda item: item[1]):
        worst_case = min(worst_case, critic_score)
        beta = min(beta, worst_case)
        if beta <= alpha:
            pruned = True
            break
    return clamp(0.65 * worst_case + 0.35 * score.overall), pruned


def optimistic_genome_bound(genome: MutationGenome) -> float:
    operator_bonus = min(0.12, 0.03 * len(genome.operators))
    depth_bonus = min(0.08, 0.03 * genome.mutation_depth)
    balance_penalty = abs(genome.novelty - genome.rhyme_density) * 0.08
    return clamp(0.82 + operator_bonus + depth_bonus - balance_penalty)


def style_quality_score(mutated_bars: list[str], persona: str | None) -> float:
    if not mutated_bars:
        return 0.0
    word_counts = [len(bar.split()) for bar in mutated_bars]
    avg_words = sum(word_counts) / len(word_counts)
    length_score = 1.0 - min(0.45, abs(avg_words - 9.0) / 18.0)
    overlong_penalty = 0.2 if any(count > MAX_WORDS_PER_BAR for count in word_counts) else 0.0
    rhyme_score = ending_repetition_score(mutated_bars)
    persona_score = 0.08 if persona and any(persona.lower() in bar.lower() for bar in mutated_bars) else 0.0
    return clamp(length_score + 0.18 * rhyme_score + persona_score - overlong_penalty)


def ending_repetition_score(bars: list[str]) -> float:
    endings = []
    for bar in bars:
        words = normalize_words(bar)
        if words:
            endings.append(words[-1][-3:])
    if not endings:
        return 0.0
    strongest_family = max(endings.count(ending) for ending in set(endings))
    return strongest_family / len(endings)


def is_non_empty_string_list(value: Any) -> bool:
    return isinstance(value, list) and bool(value) and all(isinstance(item, str) and item.strip() for item in value)


def valid_spans(spans: Any, input_bar_count: int) -> bool:
    if not isinstance(spans, list) or not spans:
        return False
    for span in spans:
        if not isinstance(span, dict):
            return False
        start = span.get("start")
        end = span.get("end")
        if not isinstance(start, int) or not isinstance(end, int) or not 0 <= start <= end < input_bar_count:
            return False
    return True


def persona_overused(mutated_bars: list[str], persona: str | None) -> bool:
    if not persona:
        return False
    joined = "\n".join(mutated_bars).lower()
    return joined.count(persona.lower()) > max(2, len(mutated_bars) // 2)


def has_duplicate_or_boilerplate_bars(mutated_bars: list[str]) -> bool:
    normalized = [bar.strip().lower() for bar in mutated_bars]
    if len(set(normalized)) != len(normalized):
        return True
    joined = "\n".join(normalized)
    return any(phrase in joined for phrase in BOILERPLATE_PHRASES)


def phrase_copy_ratio(bars: list[str], seed: str) -> float:
    seed_ngrams = ngrams(normalize_words(seed), 4)
    if not seed_ngrams:
        return 0.0
    output_ngrams = set()
    for bar in bars:
        output_ngrams.update(ngrams(normalize_words(bar), 4))
    return len(seed_ngrams & output_ngrams) / len(seed_ngrams)


def normalize_words(text: str) -> list[str]:
    return [word.strip(".,;:!?").lower() for word in text.split() if word.strip(".,;:!?")]


def ngrams(words: list[str], size: int) -> set[tuple[str, ...]]:
    if len(words) < size:
        return set()
    return {tuple(words[index : index + size]) for index in range(len(words) - size + 1)}


def level_to_float(value: str | None, default: float) -> float:
    if value is None:
        return default
    normalized = value.lower().replace("-", "_")
    if "very_high" in normalized:
        return 0.9
    if "medium_high" in normalized:
        return 0.68
    if "high" in normalized:
        return 0.75
    if "medium_low" in normalized:
        return 0.38
    if "low" in normalized:
        return 0.25
    if "medium" in normalized:
        return 0.5
    return default


def clamp(value: float, minimum: float = 0.0, maximum: float = 1.0) -> float:
    return min(maximum, max(minimum, value))
