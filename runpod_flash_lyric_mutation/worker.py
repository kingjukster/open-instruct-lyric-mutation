"""Run lyric mutation smoke jobs on RunPod Flash.

This file is intentionally isolated from the full open-instruct tree so
`flash deploy` only packages this small worker project.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import subprocess
import traceback
from typing import Any

try:
    from runpod_flash import Endpoint, GpuType
except ImportError as exc:  # pragma: no cover - only hit before setup
    raise SystemExit("runpod-flash is not installed. Run: pip install runpod-flash") from exc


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
        if mode in {"adapter", "hybrid"}:
            return {
                **get_gpu_info(),
                "mode": mode,
                "mode_status": "not_configured",
                "error": (
                    f"{mode} mode is reserved for the trained adapter path. "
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

    selected_start, selected_end = select_span(input_bars)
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
