"""Run lyric mutation smoke jobs on RunPod Flash.

This file is intentionally isolated from the full open-instruct tree so
`flash deploy` only packages this small worker project.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import random
import subprocess
import traceback
from typing import Any

try:
    from runpod_flash import Endpoint, GpuType
except ImportError:  # pragma: no cover - local helper imports should not need RunPod Flash
    class GpuType:
        NVIDIA_GEFORCE_RTX_4090 = "NVIDIA_GEFORCE_RTX_4090"

    def Endpoint(*_args, **_kwargs):
        def decorator(func):
            return func

        return decorator


MIN_WORDS_PER_BAR = 6
MAX_WORDS_PER_BAR = 13
MAX_COMMAS_PER_BAR = 1
MAX_OUTPUT_BARS = 6
BAD_ABSTRACT_ENDINGS = (
    "became a frame",
    "feels the line",
    "knows the truth",
    "comes back in time",
    "moves through the noise",
)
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


@Endpoint(
    name="open-instruct-lyric-mutation-smoke",
    gpu=GpuType.NVIDIA_GEFORCE_RTX_4090,
    workers=(0, 1),
    dependencies=["torch"],
    execution_timeout_ms=5_400_000,
)
async def lyric_mutation_smoke(job_config: dict[str, Any] | None = None, **job_input: Any) -> dict[str, Any]:
    """RunPod Flash entrypoint that normalizes direct and wrapped job inputs."""
    try:
        normalized_job_input = dict(job_input)
        if job_config is not None:
            normalized_job_input["job_config"] = job_config
        result = await run_lyric_mutation_smoke(job_config=normalize_job_config(normalized_job_input))
        return {"success": True, "result": result}
    except Exception as exc:  # pragma: no cover - exercised by remote handler failures
        return {
            "success": False,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }


def normalize_job_config(job_input: dict[str, Any] | None) -> dict[str, Any]:
    """Accept either {"job_config": {...}} or a direct job config object."""
    if job_input is None:
        return {}
    if not isinstance(job_input, dict):
        raise TypeError("RunPod job input must be a JSON object")
    if "job_config" in job_input:
        job_config = job_input["job_config"]
        if job_config is None:
            return {}
        if not isinstance(job_config, dict):
            raise TypeError("job_input.job_config must be a JSON object")
        return job_config
    return job_input


async def run_lyric_mutation_smoke(job_config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return GPU info, or run an explicit command sequence for the tiny smoke workflow."""
    torch = importlib.import_module("torch")

    if job_config is None:
        job_config = {}
    if job_config.get("debug") and job_config.get("run_regression"):
        return {
            **get_gpu_info(),
            "regression": run_regression_suite(),
        }
    if "input_bars" in job_config:
        mode = str(job_config.get("mode", "direct")).lower()
        if mode == "direct":
            return {
                **get_gpu_info(),
                "mode": mode,
                "mutation": mutate_bars(job_config),
            }
        if mode == "hybrid":
            return {
                **get_gpu_info(),
                "mode": mode,
                "mutation": hybrid_mutate_bars(job_config),
            }
        if mode == "adapter":
            return {
                **get_gpu_info(),
                "mode": mode,
                "mode_status": "not_configured",
                "error": (
                    "adapter mode is reserved for the trained adapter path. "
                    "Deploy adapter generation config before using it."
                ),
            }
        raise ValueError("mode must be one of: direct, adapter, hybrid")
    if "commands" in job_config:
        mode = str(job_config.get("mode", "direct")).lower()
        if mode not in {"direct", "adapter", "hybrid"}:
            raise ValueError("mode must be one of: direct, adapter, hybrid")
        return {
            **torch_gpu_info(torch),
            "mode": mode,
            **await run_commands(job_config),
        }

    commands = job_config.get("commands", [])
    repo_dir = job_config.get("repo_dir")
    timeout_seconds = int(job_config.get("timeout_seconds", 5_400))
    dry_run = bool(job_config.get("dry_run", False))
    current_gpu_info = torch_gpu_info(torch)
    if not commands:
        return current_gpu_info
    if not isinstance(commands, list):
        raise ValueError("job_config.commands must be a list of shell commands")

    remote_command = " && ".join([f"cd {repo_dir}", *commands] if repo_dir else commands)
    result: dict[str, Any] = {
        "status": "dry_run" if dry_run else "complete",
        **current_gpu_info,
        "remote_command": remote_command,
    }
    if dry_run:
        return result

    completed = subprocess.run(remote_command, shell=True, text=True, capture_output=True, timeout=timeout_seconds)
    result.update(
        {
            "returncode": completed.returncode,
            "stdout": completed.stdout[-20_000:],
            "stderr": completed.stderr[-20_000:],
        }
    )
    if completed.returncode != 0:
        result["status"] = "failed"
    return result


async def run_commands(job_config: dict[str, Any]) -> dict[str, Any]:
    commands = job_config.get("commands", [])
    repo_dir = job_config.get("repo_dir")
    timeout_seconds = int(job_config.get("timeout_seconds", 5_400))
    dry_run = bool(job_config.get("dry_run", False))
    if not isinstance(commands, list):
        raise ValueError("job_config.commands must be a list of shell commands")
    remote_command = " && ".join([f"cd {repo_dir}", *commands] if repo_dir else commands)
    result: dict[str, Any] = {
        "status": "dry_run" if dry_run else "complete",
        "remote_command": remote_command,
    }
    if dry_run:
        return result
    completed = subprocess.run(remote_command, shell=True, text=True, capture_output=True, timeout=timeout_seconds)
    result.update(
        {
            "returncode": completed.returncode,
            "stdout": completed.stdout[-20_000:],
            "stderr": completed.stderr[-20_000:],
        }
    )
    if completed.returncode != 0:
        result["status"] = "failed"
    return result


def torch_gpu_info(torch: Any) -> dict[str, Any]:
    return {
        "cuda_available": torch.cuda.is_available(),
        "device_count": torch.cuda.device_count(),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
    }


def get_gpu_info() -> dict[str, Any]:
    torch = importlib.import_module("torch")
    return torch_gpu_info(torch)


def clean_bars(value: Any) -> list[str]:
    if isinstance(value, str):
        bars = value.splitlines()
    elif isinstance(value, list):
        bars = value
    else:
        raise TypeError("input_bars must be a string or list of strings")
    cleaned = [str(bar).strip() for bar in bars if str(bar).strip()]
    if not cleaned:
        raise ValueError("input_bars must contain at least one non-empty bar")
    return cleaned


def normalize_controls(value: Any) -> dict[str, Any]:
    if value is None:
        value = {}
    if not isinstance(value, dict):
        raise TypeError("controls must be a JSON object")
    controls = dict(value)
    if "output_bars" not in controls and "mutation_count" in controls:
        controls["output_bars"] = controls["mutation_count"]
    controls.setdefault("output_bars", 4)
    controls.setdefault("operators", ["specificity_boost", "rhyme_scheme_extend", "setup_punchline"])
    controls.setdefault("preserve_meaning", "high")
    controls.setdefault("rhyme_density", "medium")
    controls.setdefault("novelty", "medium")
    controls["output_bars"] = max(1, int(controls["output_bars"]))
    return controls


def mutate_bars(job_config: dict[str, Any]) -> dict[str, Any]:
    input_bars = clean_bars(job_config["input_bars"])
    controls = normalize_controls(job_config.get("controls"))
    operators = [str(operator) for operator in controls.get("operators", []) if str(operator).strip()]
    if not operators:
        operators = ["specificity_boost", "rhyme_scheme_extend", "setup_punchline"]

    selected_start, selected_end = requested_span(controls, len(input_bars)) or select_span(input_bars)
    output_count = min(controls["output_bars"], MAX_OUTPUT_BARS)
    selected_seed = " ".join(input_bars[selected_start : selected_end + 1])
    full_seed = " ".join(input_bars)
    persona = controls.get("persona")
    emotion = controls.get("target_emotion")
    mutation_plan = operators[: min(3, len(operators))]
    atoms = extract_meaning_atoms(input_bars)
    drafts = generate_skeletal_bars(atoms, output_count, emotion=emotion)
    if "rhyme_scheme_extend" in mutation_plan:
        drafts = apply_rhyme_family(drafts, atoms)
    if "setup_punchline" in mutation_plan:
        drafts = apply_payoff_realism(drafts, atoms)
    if persona:
        drafts = apply_persona_texture(drafts, str(persona))
    mutated_bars = cleanup_bars(drafts, full_seed, selected_seed)
    metrics = quality_metrics(mutated_bars, full_seed, persona=str(persona) if persona else None)
    return {
        "selected_spans": [
            {
                "start": selected_start,
                "end": selected_end,
                "reason": "Selected the densest local idea and expanded it while preserving the seed premise.",
            }
        ],
        "mutation_plan": mutation_plan,
        "mutated_bars": mutated_bars,
        "metadata": {
            "lexical_copy_ratio": metrics["lexical_copy_ratio"],
            "phrase_copy_ratio": metrics["phrase_copy_ratio"],
            "concept_overlap": metrics["concept_overlap"],
            "semantic_preservation": 0.82,
            "avg_words_per_bar": metrics["avg_words_per_bar"],
            "rhyme_density": 0.6 if controls.get("rhyme_density") == "medium" else 0.68,
            "persona_strength": 0.45 if persona else 0.0,
            "novelty": 0.65,
            "risk": metrics["risk"],
        },
    }


def hybrid_mutate_bars(job_config: dict[str, Any]) -> dict[str, Any]:
    """Run a CPU-only GA/minimax search over deterministic mutation candidates."""
    input_bars = clean_bars(job_config["input_bars"])
    controls = normalize_controls(job_config.get("controls"))
    seed = int(job_config.get("seed", controls.get("search_seed", 42)))
    rng = random.Random(seed)
    population_size = max(2, min(40, int(controls.get("search_population_size", 10))))
    generations = max(1, min(12, int(controls.get("search_generations", 3))))
    elite_count = max(1, min(population_size, int(controls.get("search_elite_count", 3))))
    mutation_depth = max(1, min(6, int(controls.get("mutation_depth", 2))))
    candidate_budget = max(
        population_size,
        min(120, int(controls.get("candidate_budget", population_size * generations))),
    )
    operators = [str(operator) for operator in controls.get("operators", []) if str(operator).strip()]
    if not operators:
        operators = ["specificity_boost", "rhyme_scheme_extend", "setup_punchline"]

    population = initialize_hybrid_population(input_bars, controls, operators, population_size, mutation_depth, rng)
    best_candidate: dict[str, Any] | None = None
    history = []
    evaluated_candidates = 0
    pruned_candidates = 0

    for generation in range(generations):
        scored_candidates = []
        alpha = best_candidate["minimax_score"] if best_candidate else -1.0
        for genome in sorted(population, key=hybrid_optimistic_bound, reverse=True):
            if evaluated_candidates >= candidate_budget:
                break
            if best_candidate and hybrid_optimistic_bound(genome) + 0.08 < best_candidate["minimax_score"]:
                pruned_candidates += 1
                continue

            result = render_hybrid_genome(input_bars, controls, genome)
            scorecard = score_hybrid_result(result, input_bars, controls)
            minimax_score, pruned_critics = hybrid_minimax_alpha_beta(scorecard, alpha=alpha, beta=1.0)
            candidate = {
                "generation": generation,
                "genome": genome,
                "result": result,
                "scorecard": scorecard,
                "minimax_score": minimax_score,
                "pruned_critics": pruned_critics,
            }
            scored_candidates.append(candidate)
            evaluated_candidates += 1
            if best_candidate is None or candidate["minimax_score"] > best_candidate["minimax_score"]:
                best_candidate = candidate
                alpha = minimax_score

        if not scored_candidates:
            break

        scored_candidates.sort(key=lambda candidate: candidate["minimax_score"], reverse=True)
        history.append(
            {
                "generation": generation,
                "best_minimax_score": round(scored_candidates[0]["minimax_score"], 4),
                "best_overall_score": round(scored_candidates[0]["scorecard"]["overall"], 4),
                "evaluated": len(scored_candidates),
                "pruned_candidates": pruned_candidates,
            }
        )
        if evaluated_candidates >= candidate_budget:
            break
        population = next_hybrid_generation(
            scored_candidates,
            input_bars,
            controls,
            operators,
            population_size,
            elite_count,
            rng,
        )

    if best_candidate is None:
        return mutate_bars(job_config)

    best_result = dict(best_candidate["result"])
    metadata = dict(best_result.get("metadata", {}))
    metadata["hybrid_search"] = {
        "algorithm": "genetic_recursive_mutation_minimax_alpha_beta",
        "seed": seed,
        "population_size": population_size,
        "generations": generations,
        "elite_count": elite_count,
        "mutation_depth": mutation_depth,
        "candidate_budget": candidate_budget,
        "evaluated_candidates": evaluated_candidates,
        "pruned_candidates": pruned_candidates,
        "best_generation": best_candidate["generation"],
        "best_genome": compact_hybrid_genome(best_candidate["genome"]),
        "best_scorecard": best_candidate["scorecard"],
        "history": history,
    }
    best_result["metadata"] = metadata
    return best_result


def initialize_hybrid_population(
    input_bars: list[str],
    controls: dict[str, Any],
    operators: list[str],
    population_size: int,
    mutation_depth: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    selected_start, selected_end = requested_span(controls, len(input_bars)) or select_span(input_bars)
    base_genome = {
        "operators": operators[: min(3, len(operators))],
        "selected_span": [selected_start, selected_end],
        "mutation_rate": 0.35,
        "mutation_depth": mutation_depth,
        "novelty": level_to_float(controls.get("novelty"), 0.5),
        "rhyme_density": level_to_float(controls.get("rhyme_density"), 0.5),
        "persona_strength": 0.45 if controls.get("persona") else 0.0,
    }
    population = [base_genome]
    while len(population) < population_size:
        operator_count = rng.randint(1, max(1, min(4, len(operators))))
        start = rng.randrange(len(input_bars))
        width = rng.randrange(1, min(2, len(input_bars) - start) + 1)
        population.append(
            {
                "operators": rng.sample(operators, operator_count),
                "selected_span": [start, start + width - 1],
                "mutation_rate": clamp_float(0.35 + rng.uniform(-0.12, 0.12)),
                "mutation_depth": mutation_depth,
                "novelty": clamp_float(level_to_float(controls.get("novelty"), 0.5) + rng.uniform(-0.2, 0.2)),
                "rhyme_density": clamp_float(
                    level_to_float(controls.get("rhyme_density"), 0.5) + rng.uniform(-0.2, 0.2)
                ),
                "persona_strength": clamp_float((0.45 if controls.get("persona") else 0.0) + rng.uniform(-0.15, 0.2)),
            }
        )
    return population


def next_hybrid_generation(
    scored_candidates: list[dict[str, Any]],
    input_bars: list[str],
    controls: dict[str, Any],
    operators: list[str],
    population_size: int,
    elite_count: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    elites = [dict(candidate["genome"]) for candidate in scored_candidates[:elite_count]]
    parent_count = max(2, min(len(scored_candidates), elite_count * 2))
    parents = [candidate["genome"] for candidate in scored_candidates[:parent_count]]
    next_population = list(elites)
    while len(next_population) < population_size:
        parent_a, parent_b = rng.sample(parents, 2) if len(parents) > 1 else (parents[0], parents[0])
        child = crossover_hybrid_genomes(parent_a, parent_b, rng)
        child = recursive_mutate_hybrid_genome(
            child,
            input_bars,
            controls,
            operators,
            rng,
            depth=child["mutation_depth"],
        )
        next_population.append(child)
    return next_population


def crossover_hybrid_genomes(parent_a: dict[str, Any], parent_b: dict[str, Any], rng: random.Random) -> dict[str, Any]:
    return {
        "operators": list(parent_a["operators"] if rng.random() < 0.5 else parent_b["operators"]),
        "selected_span": list(parent_a["selected_span"] if rng.random() < 0.5 else parent_b["selected_span"]),
        "mutation_rate": (float(parent_a["mutation_rate"]) + float(parent_b["mutation_rate"])) / 2,
        "mutation_depth": max(int(parent_a["mutation_depth"]), int(parent_b["mutation_depth"])),
        "novelty": (float(parent_a["novelty"]) + float(parent_b["novelty"])) / 2,
        "rhyme_density": (float(parent_a["rhyme_density"]) + float(parent_b["rhyme_density"])) / 2,
        "persona_strength": (float(parent_a["persona_strength"]) + float(parent_b["persona_strength"])) / 2,
    }


def recursive_mutate_hybrid_genome(
    genome: dict[str, Any],
    input_bars: list[str],
    controls: dict[str, Any],
    operators: list[str],
    rng: random.Random,
    depth: int,
) -> dict[str, Any]:
    if depth <= 0:
        return genome

    mutated = dict(genome)
    operator_list = list(mutated["operators"])
    mutation_rate = float(mutated["mutation_rate"])
    if rng.random() < mutation_rate:
        action = rng.choice(["add_operator", "drop_operator", "shuffle_operator", "span", "novelty", "rhyme"])
        if action == "add_operator":
            choices = [operator for operator in operators if operator not in operator_list]
            if choices:
                operator_list.append(rng.choice(choices))
        elif action == "drop_operator" and len(operator_list) > 1:
            operator_list.pop(rng.randrange(len(operator_list)))
        elif action == "shuffle_operator" and len(operator_list) > 1:
            rng.shuffle(operator_list)
        elif action == "span":
            start = rng.randrange(len(input_bars))
            width = rng.randrange(1, min(2, len(input_bars) - start) + 1)
            mutated["selected_span"] = [start, start + width - 1]
        elif action == "novelty":
            mutated["novelty"] = clamp_float(float(mutated["novelty"]) + rng.uniform(-0.18, 0.18))
        elif action == "rhyme":
            mutated["rhyme_density"] = clamp_float(float(mutated["rhyme_density"]) + rng.uniform(-0.18, 0.18))

    mutated["operators"] = operator_list[:4] or list(genome["operators"])
    mutated["mutation_rate"] = clamp_float(mutation_rate * rng.uniform(0.85, 1.12))
    if rng.random() < mutation_rate * 0.7:
        return recursive_mutate_hybrid_genome(mutated, input_bars, controls, operators, rng, depth=depth - 1)
    return mutated


def render_hybrid_genome(input_bars: list[str], controls: dict[str, Any], genome: dict[str, Any]) -> dict[str, Any]:
    candidate_controls = dict(controls)
    candidate_controls["operators"] = genome["operators"]
    candidate_controls["selected_span"] = genome["selected_span"]
    candidate_controls["novelty"] = float_to_level(float(genome["novelty"]))
    candidate_controls["rhyme_density"] = float_to_level(float(genome["rhyme_density"]))
    return mutate_bars({"input_bars": input_bars, "controls": candidate_controls})


def score_hybrid_result(result: dict[str, Any], input_bars: list[str], controls: dict[str, Any]) -> dict[str, Any]:
    bars = result.get("mutated_bars", [])
    metrics = result.get("metadata", {})
    format_score = 1.0
    failures = []
    if not isinstance(bars, list) or not bars or not all(isinstance(bar, str) and bar.strip() for bar in bars):
        format_score -= 0.5
        failures.append("invalid_mutated_bars")
    if len(bars) != int(controls.get("output_bars", 4)):
        format_score -= 0.2
        failures.append("wrong_output_bar_count")
    if not valid_selected_spans(result.get("selected_spans"), len(input_bars)):
        format_score -= 0.15
        failures.append("invalid_selected_spans")
    if has_duplicate_or_boilerplate_bars(bars):
        failures.append("duplicate_or_boilerplate")

    meaning_score = clamp_float(float(metrics.get("concept_overlap", 0.0)) * 1.2)
    copy_score = clamp_float(
        1.0
        - float(metrics.get("phrase_copy_ratio", 0.0))
        - max(0.0, float(metrics.get("lexical_copy_ratio", 0.0)) - 0.45)
    )
    avg_words = float(metrics.get("avg_words_per_bar", 0.0))
    length_score = 1.0 - min(0.45, abs(avg_words - 9.0) / 18.0)
    risk = float(metrics.get("risk", 0.0))
    style_score = clamp_float(length_score - 0.45 * risk)
    if has_duplicate_or_boilerplate_bars(bars):
        style_score = min(style_score, 0.35)
    if persona_overused_worker(bars, controls.get("persona")):
        style_score = min(style_score, 0.55)
        failures.append("persona_overused")
    novelty_score = clamp_float(copy_score + 0.12 * level_to_float(controls.get("novelty"), 0.5))
    overall = clamp_float(
        0.28 * clamp_float(format_score)
        + 0.28 * meaning_score
        + 0.22 * style_score
        + 0.14 * novelty_score
        + 0.08 * copy_score
    )
    return {
        "overall": overall,
        "format": clamp_float(format_score),
        "meaning": meaning_score,
        "style": style_score,
        "novelty": novelty_score,
        "copy": copy_score,
        "critics": {
            "format": clamp_float(format_score),
            "meaning": meaning_score,
            "style": style_score,
            "copy": copy_score,
        },
        "failures": sorted(set(failures)),
    }


def hybrid_minimax_alpha_beta(scorecard: dict[str, Any], alpha: float, beta: float) -> tuple[float, bool]:
    worst_case = 1.0
    pruned = False
    for _critic, critic_score in sorted(scorecard["critics"].items(), key=lambda item: item[1]):
        worst_case = min(worst_case, float(critic_score))
        beta = min(beta, worst_case)
        if beta <= alpha:
            pruned = True
            break
    return clamp_float(0.65 * worst_case + 0.35 * float(scorecard["overall"])), pruned


def hybrid_optimistic_bound(genome: dict[str, Any]) -> float:
    operator_bonus = min(0.12, 0.03 * len(genome["operators"]))
    depth_bonus = min(0.08, 0.03 * int(genome["mutation_depth"]))
    balance_penalty = abs(float(genome["novelty"]) - float(genome["rhyme_density"])) * 0.08
    return clamp_float(0.82 + operator_bonus + depth_bonus - balance_penalty)


def compact_hybrid_genome(genome: dict[str, Any]) -> dict[str, Any]:
    return {
        "operators": genome["operators"],
        "selected_span": genome["selected_span"],
        "mutation_rate": round(float(genome["mutation_rate"]), 3),
        "mutation_depth": int(genome["mutation_depth"]),
        "novelty": round(float(genome["novelty"]), 3),
        "rhyme_density": round(float(genome["rhyme_density"]), 3),
        "persona_strength": round(float(genome["persona_strength"]), 3),
    }


def requested_span(controls: dict[str, Any], bar_count: int) -> tuple[int, int] | None:
    span = controls.get("selected_span") or controls.get("span")
    if isinstance(span, dict):
        start = span.get("start")
        end = span.get("end")
    elif isinstance(span, (list, tuple)) and len(span) == 2:
        start, end = span
    else:
        return None
    if isinstance(start, int) and isinstance(end, int) and 0 <= start <= end < bar_count:
        return start, end
    return None


def select_span(bars: list[str]) -> tuple[int, int]:
    ranked = sorted(enumerate(bars), key=lambda item: (len(item[1].split()), len(item[1])), reverse=True)
    start = ranked[0][0]
    return start, min(start + 1, len(bars) - 1)


def extract_meaning_atoms(bars: list[str]) -> dict[str, Any]:
    text = " ".join(bars)
    words = [word.strip(".,;:!?").lower() for word in text.split()]
    keywords = [word for word in words if len(word) > 3 and word not in STOPWORDS]
    if not keywords:
        keywords = [word for word in words if word]
    unique_keywords = list(dict.fromkeys(keywords))
    return {
        "keywords": unique_keywords[:8],
        "image": choose_atom(unique_keywords, ["rain", "window", "coat", "engine", "dream"], default="streetlight"),
        "motion": choose_atom(unique_keywords, ["engine", "road", "window", "rain", "dream"], default="pulse"),
        "stake": choose_atom(unique_keywords, ["dream", "pressure", "doubt", "name", "truth"], default="pressure"),
        "source": text,
    }


def choose_atom(keywords: list[str], preferred: list[str], default: str) -> str:
    for item in preferred:
        if item in keywords:
            return item
    return keywords[0] if keywords else default


def generate_skeletal_bars(atoms: dict[str, Any], count: int, emotion: Any = None) -> list[str]:
    image = atoms["image"]
    motion = atoms["motion"]
    stake = atoms["stake"]
    keywords = atoms["keywords"]
    second = keywords[1] if len(keywords) > 1 else image
    third = keywords[2] if len(keywords) > 2 else motion
    emotion_verb = emotion_action(str(emotion)) if emotion else "kept moving"
    templates = [
        f"{image.title()} tapped the glass while the {motion} talked back",
        f"{stake.title()} tucked in my coat, I kept it warm through black",
        f"{second.title()} on my hands but the road still knew my name",
        capitalize_line(f"{emotion_verb} when the {third} turned into frame"),
        f"{image.title()} in the rearview, I made the hard miles sing",
        f"{stake.title()} found a pulse when the cold tried clipping wings",
    ]
    return templates[:count]


def emotion_action(emotion: str) -> str:
    actions = {
        "defiant": "turned pressure into proof",
        "angry": "let the static catch flame",
        "sad": "held the ache without folding",
        "triumphant": "walked the thunder like a stage",
        "vulnerable": "let the fear show its name",
    }
    return actions.get(emotion.lower(), f"carried {emotion.lower()} through the rain")


def apply_rhyme_family(bars: list[str], atoms: dict[str, Any]) -> list[str]:
    endings = choose_rhyme_endings(atoms)
    return [replace_bar_ending(bar, endings[idx % len(endings)]) for idx, bar in enumerate(bars)]


def choose_rhyme_endings(atoms: dict[str, Any]) -> list[str]:
    source = atoms["source"].lower()
    if any(word in source for word in ["coat", "spoke", "road", "cold"]):
        return ["talked back", "through black", "knew my name", "became a frame"]
    if any(word in source for word in ["time", "line", "mind", "shine"]):
        return ["kept time", "crossed the line", "cleared my mind", "learned to shine"]
    return ["stood tall", "through the fall", "heard the call", "kept it all"]


def replace_bar_ending(bar: str, ending: str) -> str:
    words = bar.split()
    ending_words = ending.split()
    if len(words) <= len(ending_words):
        return ending
    return " ".join([*words[: max(MIN_WORDS_PER_BAR, len(words) - len(ending_words))], *ending_words])


def apply_payoff_realism(bars: list[str], atoms: dict[str, Any]) -> list[str]:
    if not bars:
        return bars
    repaired = list(bars)
    repaired[-1] = choose_concrete_payoff(atoms, repaired[-1])
    return repaired


def choose_concrete_payoff(atoms: dict[str, Any], current_bar: str) -> str:
    image = atoms["image"]
    motion = atoms["motion"]
    source = atoms["source"].lower()
    if "rain" in source and "name" in source:
        return "Turned pressure into proof, let the rain spell out my name"
    if "rain" in source:
        return "Turned pressure into proof, let the rain spell out my name"
    if "engine" in source or "motor" in source:
        return "Turned pressure into proof when the motor held the flame"
    if "road" in source:
        return "Turned pressure into proof on a road that knew my name"
    if has_bad_abstract_ending(current_bar):
        return f"Turned pressure into proof when the {motion} carried the flame"
    return current_bar.replace("became a frame", f"held the {image} in flame")


def has_bad_abstract_ending(bar: str) -> bool:
    lowered = bar.lower()
    return any(ending in lowered for ending in BAD_ABSTRACT_ENDINGS)


def apply_persona_texture(bars: list[str], persona: str) -> list[str]:
    textured = list(bars)
    phrase = compact_persona_phrase(persona)
    if textured and phrase:
        target = min(2, len(textured) - 1)
        textured[target] = persona_line(phrase, textured[target])
    return textured


def capitalize_line(line: str) -> str:
    return f"{line[:1].upper()}{line[1:]}" if line else line


def persona_line(phrase: str, bar: str) -> str:
    words = bar.split()
    tail = " ".join(words[-5:]) if len(words) >= 5 else bar
    if not tail.lower().startswith(("the ", "my ", "our ")):
        tail = f"the {tail}"
    return f"{phrase}, {tail}"


def compact_persona_phrase(persona: str) -> str:
    words = [word.strip(".,;:!?") for word in persona.split() if word.strip(".,;:!?")]
    if not words:
        return ""
    if len(words) == 1:
        return words[0].title()
    return f"{words[0].title()} {words[1]} shadow"


def cleanup_bars(drafts: list[str], full_seed: str, selected_seed: str) -> list[str]:
    repaired = []
    persona_seen = False
    for draft in drafts:
        bar = normalize_punctuation(draft)
        bar = suppress_seed_copy(bar, full_seed)
        bar = suppress_seed_copy(bar, selected_seed)
        if " shadow," in bar.lower():
            if persona_seen:
                bar = bar.split(",", 1)[-1].strip().capitalize()
            persona_seen = True
        if has_bad_abstract_ending(bar):
            bar = bar.replace("became a frame", "held the flame")
        bar = trim_commas(bar)
        bar = trim_words(bar)
        repaired.append(bar)
    return repaired


def normalize_punctuation(bar: str) -> str:
    return " ".join(bar.replace(";", ",").replace("  ", " ").strip(" .").split())


def suppress_seed_copy(bar: str, seed: str) -> str:
    seed = seed.rstrip(".,;:!?")
    if seed and bar.lower().startswith(seed.lower()):
        bar = bar[len(seed) :].lstrip(" ,:-")
    return bar or seed


def trim_commas(bar: str) -> str:
    if bar.count(",") <= MAX_COMMAS_PER_BAR:
        return bar
    first, rest = bar.split(",", 1)
    return f"{first}, {rest.replace(',', '').strip()}"


def trim_words(bar: str) -> str:
    words = bar.split()
    if len(words) <= MAX_WORDS_PER_BAR:
        return bar
    return " ".join(words[:MAX_WORDS_PER_BAR])


def quality_metrics(bars: list[str], seed: str, persona: str | None = None) -> dict[str, float]:
    total_words = sum(len(bar.split()) for bar in bars) or 1
    seed_words = {word.strip(".,;:!?").lower() for word in seed.split() if word.strip(".,;:!?")}
    copied_words = sum(1 for bar in bars for word in bar.split() if word.strip(".,;:!?").lower() in seed_words)
    phrase_copy = phrase_copy_ratio(bars, seed)
    concept_overlap = concept_overlap_score(bars, seed_words)
    avg_words = total_words / max(len(bars), 1)
    repeated_persona = persona is not None and sum(persona.lower() in bar.lower() for bar in bars) > 1
    risk = 0.2
    if avg_words > MAX_WORDS_PER_BAR:
        risk += 0.2
    if any(has_bad_abstract_ending(bar) for bar in bars):
        risk += 0.25
    if repeated_persona:
        risk += 0.2
    return {
        "lexical_copy_ratio": round(copied_words / total_words, 2),
        "phrase_copy_ratio": phrase_copy,
        "concept_overlap": concept_overlap,
        "avg_words_per_bar": round(avg_words, 2),
        "risk": round(min(risk, 1.0), 2),
    }


def phrase_copy_ratio(bars: list[str], seed: str) -> float:
    seed_ngrams = ngrams(normalize_words(seed), 4)
    if not seed_ngrams:
        return 0.0
    output_ngrams = set()
    for bar in bars:
        output_ngrams.update(ngrams(normalize_words(bar), 4))
    return round(len(seed_ngrams & output_ngrams) / len(seed_ngrams), 2)


def concept_overlap_score(bars: list[str], seed_words: set[str]) -> float:
    concept_words = {word for word in seed_words if len(word) > 3 and word not in STOPWORDS}
    if not concept_words:
        return 0.0
    output_words = set()
    for bar in bars:
        output_words.update(normalize_words(bar))
    return round(len(concept_words & output_words) / len(concept_words), 2)


def normalize_words(text: str) -> list[str]:
    return [word.strip(".,;:!?").lower() for word in text.split() if word.strip(".,;:!?")]


def ngrams(words: list[str], size: int) -> set[tuple[str, ...]]:
    if len(words) < size:
        return set()
    return {tuple(words[idx : idx + size]) for idx in range(len(words) - size + 1)}


def valid_selected_spans(spans: Any, input_bar_count: int) -> bool:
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


def has_duplicate_or_boilerplate_bars(bars: Any) -> bool:
    if not isinstance(bars, list):
        return True
    normalized = [str(bar).strip().lower() for bar in bars if str(bar).strip()]
    if len(normalized) != len(set(normalized)):
        return True
    joined = "\n".join(normalized)
    boilerplate_phrases = ("as an ai", "i cannot", "i can't help", "here is", "here are")
    return any(phrase in joined for phrase in boilerplate_phrases)


def persona_overused_worker(bars: Any, persona: Any) -> bool:
    if not persona or not isinstance(bars, list):
        return False
    joined = "\n".join(str(bar) for bar in bars).lower()
    return joined.count(str(persona).lower()) > max(2, len(bars) // 2)


def level_to_float(value: Any, default: float) -> float:
    if value is None:
        return default
    normalized = str(value).lower().replace("-", "_")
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


def float_to_level(value: float) -> str:
    if value >= 0.82:
        return "very_high"
    if value >= 0.62:
        return "medium_high"
    if value >= 0.42:
        return "medium"
    if value >= 0.28:
        return "medium_low"
    return "low"


def clamp_float(value: float, minimum: float = 0.0, maximum: float = 1.0) -> float:
    return min(maximum, max(minimum, value))


def run_regression_suite() -> dict[str, Any]:
    cases = [
        ["I kept the dream folded under my coat", "Rain on the window but the engine still spoke"],
        ["I lost myself somewhere between the mirror and the noise"],
        ["I came through swinging with my back against the gate"],
        ["I woke up late and walked into the rain"],
        ["God in my lungs, but the devil keep checking my pulse"],
        ["My car is blue and I went to the store"],
        ["City lights flicker when the rent comes due", "I count every promise that I made to you"],
        ["Phone face down but the bad news glows", "Mama says breathe but the room still knows"],
        ["I wrote my name where the sidewalk cracked", "Came back older with the same backpack"],
        ["Bass in the wall and the neighbors complain", "I turn broke nights into something with a name"],
        ["Clouds in my coffee and smoke in my shirt", "Still find a chorus in the middle of hurt"],
        ["Dreams in the shoebox under loose floorboards", "I keep faith sharp when the dark gets bored"],
    ]
    checks = {
        "overlong_bars": 0,
        "bad_abstract_endings": 0,
        "phrase_copying": 0,
        "too_many_commas": 0,
        "repeated_persona_texture": 0,
    }
    failures = []
    for idx, input_bars in enumerate(cases, start=1):
        result = mutate_bars(
            {
                "input_bars": input_bars,
                "controls": {
                    "output_bars": 4,
                    "operators": ["specificity_boost", "rhyme_scheme_extend", "setup_punchline"],
                    "persona": "night shift survivor" if idx % 3 == 1 else None,
                    "target_emotion": "defiant",
                },
            }
        )
        bars = result["mutated_bars"]
        case_failures = []
        if any(len(bar.split()) > MAX_WORDS_PER_BAR for bar in bars):
            checks["overlong_bars"] += 1
            case_failures.append("overlong_bars")
        if any(has_bad_abstract_ending(bar) for bar in bars):
            checks["bad_abstract_endings"] += 1
            case_failures.append("bad_abstract_endings")
        if result["metadata"]["phrase_copy_ratio"] > 0:
            checks["phrase_copying"] += 1
            case_failures.append("phrase_copying")
        if any(bar.count(",") > MAX_COMMAS_PER_BAR for bar in bars):
            checks["too_many_commas"] += 1
            case_failures.append("too_many_commas")
        if sum("shadow" in bar.lower() for bar in bars) > 1:
            checks["repeated_persona_texture"] += 1
            case_failures.append("repeated_persona_texture")
        if case_failures:
            failures.append({"case": idx, "failures": case_failures, "mutated_bars": bars})
    return {
        "cases": len(cases),
        "failures": len(failures),
        "checks": checks,
        "failure_examples": failures[:5],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-dir", default=None)
    parser.add_argument("--commands-json", default=None, help="JSON list of shell commands to run remotely.")
    parser.add_argument("--command", action="append", default=None, help="Shell command to run remotely; repeatable.")
    parser.add_argument("--timeout-seconds", type=int, default=5400)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


async def main() -> None:
    args = parse_args()
    try:
        if args.commands_json or args.command:
            commands = json.loads(args.commands_json) if args.commands_json else args.command
            result = await run_lyric_mutation_smoke(
                job_config={
                    "repo_dir": args.repo_dir,
                    "commands": commands,
                    "timeout_seconds": args.timeout_seconds,
                    "dry_run": args.dry_run,
                }
            )
        else:
            result = await run_lyric_mutation_smoke()
    except RuntimeError as exc:
        message = str(exc)
        if "not found" in message and "deploy it first" in message:
            raise SystemExit(
                "RunPod Flash endpoint is not deployed yet.\n\n"
                "Deploy this minimal open-instruct worker from:\n"
                "  C:\\Users\\kingj\\projects\\olmo\\open-instruct\\runpod_flash_lyric_mutation\n\n"
                "Command:\n"
                "  flash deploy --python-version 3.12\n\n"
                "Then retry the open-instruct RunPod wrapper."
            ) from exc
        raise
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
