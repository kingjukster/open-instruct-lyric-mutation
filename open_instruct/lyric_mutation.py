import json
import re
from dataclasses import asdict, dataclass, field
from typing import Literal

MutationOperator = Literal[
    "expand_image",
    "expand_narrative",
    "setup_punchline",
    "internal_rhyme",
    "cadence_shift",
    "persona_inject",
    "specificity_boost",
    "emotion_shift",
    "rhyme_scheme_extend",
    "perspective_shift",
    "bar_split",
    "contrast_turn",
    "wordplay_boost",
    "hookify",
    "aggression_boost",
    "vulnerability_boost",
]


@dataclass(frozen=True)
class MutationOperatorSpec:
    name: MutationOperator
    intent: str
    when_to_use: str
    constraint: str


OPERATOR_SPECS: dict[MutationOperator, MutationOperatorSpec] = {
    "expand_image": MutationOperatorSpec(
        name="expand_image",
        intent="Expand a compact idea into concrete imagery.",
        when_to_use="Use when the seed has a strong concept but thin sensory detail.",
        constraint="Keep the core image recognizable while adding related visual or physical detail.",
    ),
    "expand_narrative": MutationOperatorSpec(
        name="expand_narrative",
        intent="Turn a seed line into a short before-event-consequence sequence.",
        when_to_use="Use when a line implies a story but does not show movement.",
        constraint="Preserve the speaker, conflict, and emotional direction.",
    ),
    "setup_punchline": MutationOperatorSpec(
        name="setup_punchline",
        intent="Create tension and payoff from the seed idea.",
        when_to_use="Use when the section needs a turn, reveal, or quotable ending.",
        constraint="Do not force wordplay if it weakens meaning or tone.",
    ),
    "internal_rhyme": MutationOperatorSpec(
        name="internal_rhyme",
        intent="Increase multisyllabic and internal rhyme density.",
        when_to_use="Use when the writing is conceptually fine but rhythmically plain.",
        constraint="Meaning preservation beats rhyme density.",
    ),
    "cadence_shift": MutationOperatorSpec(
        name="cadence_shift",
        intent="Change the flow pattern while preserving meaning.",
        when_to_use="Use when the same idea should support a choppy, melodic, or denser delivery.",
        constraint="Keep bar count and readability clear.",
    ),
    "persona_inject": MutationOperatorSpec(
        name="persona_inject",
        intent="Add controlled motifs from the requested persona.",
        when_to_use="Use when the output should sound tied to a named artistic identity.",
        constraint="Avoid overloading every bar with persona keywords.",
    ),
    "specificity_boost": MutationOperatorSpec(
        name="specificity_boost",
        intent="Replace vague emotion with concrete objects, actions, settings, or stakes.",
        when_to_use="Use when a bar leans on generic pain, struggle, change, or success language.",
        constraint="Add detail without inventing contradictions to the seed.",
    ),
    "emotion_shift": MutationOperatorSpec(
        name="emotion_shift",
        intent="Preserve the seed idea while changing the emotional polarity or intensity.",
        when_to_use="Use when exploring angry, sad, triumphant, detached, or vulnerable variants.",
        constraint="The new emotion must still fit the original premise.",
    ),
    "rhyme_scheme_extend": MutationOperatorSpec(
        name="rhyme_scheme_extend",
        intent="Infer a rhyme family and continue it across the new bars.",
        when_to_use="Use when the seed has a strong end rhyme or sound anchor.",
        constraint="Do not choose awkward words solely to satisfy the rhyme.",
    ),
    "perspective_shift": MutationOperatorSpec(
        name="perspective_shift",
        intent="Rewrite from another point of view, such as second person, third person, or dialogue.",
        when_to_use="Use when narrative angle matters more than new plot.",
        constraint="Preserve who is affected and what changed.",
    ),
    "bar_split": MutationOperatorSpec(
        name="bar_split",
        intent="Split a dense or prose-like bar into cleaner rap bars.",
        when_to_use="Use when the input has too many ideas packed into one line.",
        constraint="Do not add more concepts than needed to make the section flow.",
    ),
    "contrast_turn": MutationOperatorSpec(
        name="contrast_turn",
        intent="Add duality, contradiction, or moral tension.",
        when_to_use="Use when the seed can become stronger with an opposing truth.",
        constraint="The contrast should deepen the idea, not reverse it randomly.",
    ),
    "wordplay_boost": MutationOperatorSpec(
        name="wordplay_boost",
        intent="Add a double meaning, punchline, or extended figure around a key word.",
        when_to_use="Use sparingly when the seed contains a natural wordplay anchor.",
        constraint="Avoid corny or unrelated punchlines.",
    ),
    "hookify": MutationOperatorSpec(
        name="hookify",
        intent="Add repetition, call-and-response, or melodic phrasing.",
        when_to_use="Use when the seed should become a hook, bridge, or chantable section.",
        constraint="Repeat intentionally; do not pad.",
    ),
    "aggression_boost": MutationOperatorSpec(
        name="aggression_boost",
        intent="Increase confidence, threat level, or competitive force.",
        when_to_use="Use when the same premise should land harder.",
        constraint="Keep the result lyrical rather than generic boasting.",
    ),
    "vulnerability_boost": MutationOperatorSpec(
        name="vulnerability_boost",
        intent="Expose more fear, grief, doubt, or need beneath the seed idea.",
        when_to_use="Use when emotional honesty is more valuable than bravado.",
        constraint="Stay specific and avoid melodrama.",
    ),
}


DEFAULT_OPERATORS: tuple[MutationOperator, ...] = (
    "specificity_boost",
    "rhyme_scheme_extend",
    "setup_punchline",
    "persona_inject",
    "expand_narrative",
)


@dataclass(frozen=True)
class MutationControls:
    output_bars: int = 4
    operators: list[MutationOperator] = field(default_factory=lambda: list(DEFAULT_OPERATORS))
    preserve_meaning: str = "high"
    persona: str | None = None
    target_emotion: str | None = None
    rhyme_density: str = "medium"
    novelty: str = "medium"


@dataclass(frozen=True)
class LyricMutationRequest:
    input_bars: list[str]
    controls: MutationControls = field(default_factory=MutationControls)
    surrounding_context: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class MutationSpan:
    start: int
    end: int
    reason: str


@dataclass(frozen=True)
class LyricMutationExample:
    request: LyricMutationRequest
    mutated_bars: list[str]
    selected_spans: list[MutationSpan]
    mutation_plan: list[MutationOperator]
    metadata: dict[str, float | int | str] = field(default_factory=dict)


def parse_bars(text_or_bars: str | list[str]) -> list[str]:
    raw_bars = text_or_bars if isinstance(text_or_bars, list) else text_or_bars.splitlines()
    bars = []
    for raw_bar in raw_bars:
        bar = raw_bar.strip()
        if not bar:
            continue
        bar = re.sub(r"^(?:\[\d+\]|\d+[\).:-])\s*", "", bar).strip()
        if bar:
            bars.append(bar)
    return bars


def validate_operators(operators: list[str]) -> list[MutationOperator]:
    valid_operators = set(OPERATOR_SPECS)
    unknown_operators = sorted(set(operators) - valid_operators)
    if unknown_operators:
        raise ValueError(f"Unknown mutation operators: {unknown_operators}")
    return [operator for operator in operators if operator in valid_operators]


def format_indexed_bars(bars: list[str]) -> str:
    return "\n".join(f"[{idx}] {bar}" for idx, bar in enumerate(bars))


def operator_catalog(operators: list[MutationOperator]) -> list[dict[str, str]]:
    return [asdict(OPERATOR_SPECS[operator]) for operator in operators]


def build_user_prompt(request: LyricMutationRequest) -> str:
    controls = asdict(request.controls)
    prompt = {
        "task": "mutate_lyrics",
        "input_bars": request.input_bars,
        "surrounding_context": request.surrounding_context,
        "controls": controls,
        "available_operator_specs": operator_catalog(request.controls.operators),
        "response_schema": {
            "selected_spans": [{"start": 0, "end": 0, "reason": "why this span should mutate"}],
            "mutation_plan": ["operator_name"],
            "mutated_bars": ["bar 1", "bar 2"],
            "metadata": {
                "preserve_meaning": "0.0-1.0",
                "rhyme_density": "0.0-1.0",
                "persona_strength": "0.0-1.0",
                "novelty": "0.0-1.0",
                "risk": "0.0-1.0",
            },
        },
    }
    return (
        "Mutate the input bars according to the controls. "
        "Choose the span or spans worth changing, apply only useful operators, and return JSON only.\n\n"
        f"{json.dumps(prompt, indent=2)}"
    )


def build_system_prompt() -> str:
    return (
        "You are a controlled lyric mutation engine. Preserve the seed idea, mutate one or more artistic "
        "dimensions, and produce stronger local sections. Favor concrete detail, coherent rhyme, natural cadence, "
        "and controlled persona motifs over random rewrites."
    )


def build_assistant_response(example: LyricMutationExample) -> str:
    payload = {
        "selected_spans": [asdict(span) for span in example.selected_spans],
        "mutation_plan": example.mutation_plan,
        "mutated_bars": example.mutated_bars,
        "metadata": example.metadata,
    }
    return json.dumps(payload, indent=2)


def build_sft_messages(example: LyricMutationExample) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": build_system_prompt()},
        {"role": "user", "content": build_user_prompt(example.request)},
        {"role": "assistant", "content": build_assistant_response(example)},
    ]


def example_from_record(record: dict) -> LyricMutationExample:
    input_bars = parse_bars(record.get("input_bars", record.get("input", [])))
    mutated_bars = parse_bars(record.get("mutated_bars", record.get("output_bars", record.get("output", []))))
    if not input_bars:
        raise ValueError("Record must include non-empty input_bars or input")
    if not mutated_bars:
        raise ValueError("Record must include non-empty mutated_bars, output_bars, or output")

    operators = validate_operators(record.get("operators", list(DEFAULT_OPERATORS)))
    controls = MutationControls(
        output_bars=int(record.get("target_output_bars", record.get("output_bar_count", len(mutated_bars)))),
        operators=operators,
        preserve_meaning=record.get("preserve_meaning", "high"),
        persona=record.get("persona"),
        target_emotion=record.get("target_emotion"),
        rhyme_density=record.get("rhyme_density", "medium"),
        novelty=record.get("novelty", "medium"),
    )
    selected_spans = [
        MutationSpan(
            start=int(span["start"]),
            end=int(span["end"]),
            reason=span.get("reason", "Selected as the best local mutation target."),
        )
        for span in record.get("selected_spans", [])
    ]
    if not selected_spans:
        selected_spans = [
            MutationSpan(
                start=0,
                end=len(input_bars) - 1,
                reason="The full input seed should be preserved while expanding into the target section.",
            )
        ]

    mutation_plan = validate_operators(record.get("mutation_plan", operators[: min(3, len(operators))]))
    request = LyricMutationRequest(
        input_bars=input_bars, controls=controls, surrounding_context=parse_bars(record.get("surrounding_context", []))
    )
    return LyricMutationExample(
        request=request,
        mutated_bars=mutated_bars,
        selected_spans=selected_spans,
        mutation_plan=mutation_plan,
        metadata=record.get("metadata", {}),
    )
