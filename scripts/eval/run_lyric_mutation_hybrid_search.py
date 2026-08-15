import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from runpod_flash_lyric_mutation.worker import hybrid_mutate_bars  # noqa: E402


def read_prompt_rows(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as input_file:
        for line_number, line in enumerate(input_file, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {e}") from e
    return rows


def run_hybrid_search(args) -> int:
    started_at = datetime.now(timezone.utc)
    prompt_rows = read_prompt_rows(Path(args.input_jsonl))
    output_path = Path(args.output_jsonl)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    total_seconds = 0.0

    with output_path.open("w", encoding="utf-8") as output_file:
        for index, row in enumerate(prompt_rows):
            controls = dict(row.get("controls", {}))
            controls.setdefault("search_population_size", args.search_population_size)
            controls.setdefault("search_generations", args.search_generations)
            controls.setdefault("search_elite_count", args.search_elite_count)
            controls.setdefault("mutation_depth", args.mutation_depth)
            controls.setdefault("candidate_budget", args.candidate_budget)
            controls.setdefault("search_seed", args.seed + index)

            search_started = time.perf_counter()
            result = hybrid_mutate_bars(
                {
                    "mode": "hybrid",
                    "input_bars": row["input_bars"],
                    "controls": controls,
                    "seed": args.seed + index,
                }
            )
            search_seconds = time.perf_counter() - search_started
            total_seconds += search_seconds
            output_file.write(
                json.dumps(
                    {
                        "input_bars": row["input_bars"],
                        "controls": controls,
                        "model_output": json.dumps(
                            {
                                "selected_spans": result["selected_spans"],
                                "mutation_plan": result["mutation_plan"],
                                "mutated_bars": result["mutated_bars"],
                                "metadata": result.get("metadata", {}),
                            },
                            ensure_ascii=False,
                        ),
                        "search_seconds": round(search_seconds, 4),
                        "search_metadata": result.get("metadata", {}).get("hybrid_search", {}),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    summary = {
        "started_at": started_at.isoformat(),
        "ended_at": datetime.now(timezone.utc).isoformat(),
        "input_jsonl": args.input_jsonl,
        "output_jsonl": args.output_jsonl,
        "prompt_count": len(prompt_rows),
        "total_search_seconds": round(total_seconds, 4),
        "seconds_per_prompt": round(total_seconds / max(len(prompt_rows), 1), 4),
        "search_population_size": args.search_population_size,
        "search_generations": args.search_generations,
        "search_elite_count": args.search_elite_count,
        "mutation_depth": args.mutation_depth,
        "candidate_budget": args.candidate_budget,
        "seed": args.seed,
    }
    if args.summary_md:
        summary_path = Path(args.summary_md)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        lines = ["# Lyric Mutation Local Hybrid Search", ""]
        for key, value in summary.items():
            lines.append(f"- {key}: {value}")
        summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if args.log_json:
        log_path = Path(args.log_json)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"wrote hybrid outputs: {output_path}")
    print(f"seconds per prompt: {summary['seconds_per_prompt']}")
    return 0


def parse_args():
    parser = argparse.ArgumentParser(description="Run local CPU lyric mutation hybrid search.")
    parser.add_argument("--input_jsonl", default="data/lyric_mutation_test_prompts.jsonl")
    parser.add_argument("--output_jsonl", default="outputs/lyric_mutation_hybrid/generated_test_outputs.jsonl")
    parser.add_argument("--summary_md", default="outputs/lyric_mutation_hybrid/run_summary.md")
    parser.add_argument("--log_json", default="outputs/lyric_mutation_hybrid/search_metrics.json")
    parser.add_argument("--search_population_size", type=int, default=10)
    parser.add_argument("--search_generations", type=int, default=3)
    parser.add_argument("--search_elite_count", type=int, default=3)
    parser.add_argument("--mutation_depth", type=int, default=2)
    parser.add_argument("--candidate_budget", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    return run_hybrid_search(parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
