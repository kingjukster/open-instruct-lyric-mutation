import argparse
import json
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from open_instruct.lyric_mutation import DEFAULT_OPERATORS  # noqa: E402

ALLOWED_OPERATORS = set(DEFAULT_OPERATORS)
BOILERPLATE_PHRASES = ("as an ai", "i cannot", "i can't help", "here is", "here are")


def is_non_empty_string_list(value) -> bool:
    return isinstance(value, list) and bool(value) and all(isinstance(item, str) and item.strip() for item in value)


def valid_spans(spans, input_bar_count: int) -> bool:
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
    count = joined.count(persona.lower())
    return count > max(2, len(mutated_bars) // 2)


def has_duplicate_or_boilerplate_bars(mutated_bars: list[str]) -> bool:
    normalized = [bar.strip().lower() for bar in mutated_bars]
    if len(set(normalized)) != len(normalized):
        return True
    joined = "\n".join(normalized)
    return any(phrase in joined for phrase in BOILERPLATE_PHRASES)


def evaluate_record(row: dict) -> tuple[bool, list[str]]:
    failures = []
    input_bars = row.get("input_bars", [])
    controls = row.get("controls", {})
    model_output = row.get("model_output")

    if not is_non_empty_string_list(input_bars):
        failures.append("invalid_input_bars")
    if not isinstance(controls, dict):
        failures.append("invalid_controls")
        controls = {}
    if not isinstance(model_output, str) or not model_output.strip():
        failures.append("empty_model_output")
        return False, failures

    try:
        payload = json.loads(model_output)
    except json.JSONDecodeError:
        failures.append("invalid_json")
        return False, failures

    for field in ["selected_spans", "mutation_plan", "mutated_bars"]:
        if field not in payload:
            failures.append(f"missing_{field}")

    mutated_bars = payload.get("mutated_bars")
    if not is_non_empty_string_list(mutated_bars):
        failures.append("invalid_mutated_bars")
        mutated_bars = []

    expected_output_bars = controls.get("output_bars")
    if isinstance(expected_output_bars, int) and mutated_bars and len(mutated_bars) != expected_output_bars:
        failures.append("wrong_output_bar_count")

    if not valid_spans(payload.get("selected_spans"), len(input_bars)):
        failures.append("invalid_selected_spans")

    allowed_operators = set(controls.get("operators", [])) or ALLOWED_OPERATORS
    mutation_plan = payload.get("mutation_plan")
    if not isinstance(mutation_plan, list) or not mutation_plan:
        failures.append("invalid_mutation_plan")
    else:
        for operator in mutation_plan:
            if operator not in ALLOWED_OPERATORS:
                failures.append("unknown_operator")
            elif operator not in allowed_operators:
                failures.append("disallowed_operator")

    if mutated_bars and has_duplicate_or_boilerplate_bars(mutated_bars):
        failures.append("duplicate_or_boilerplate")

    if mutated_bars and persona_overused(mutated_bars, controls.get("persona")):
        failures.append("persona_overused")

    return not failures, failures


def evaluate_jsonl(input_jsonl: Path) -> tuple[int, int, Counter]:
    passed = 0
    failed = 0
    failure_counts = Counter()
    with input_jsonl.open(encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                failed += 1
                failure_counts["invalid_record_json"] += 1
                continue
            ok, failures = evaluate_record(row)
            if ok:
                passed += 1
            else:
                failed += 1
                for failure in failures:
                    failure_counts[failure] += 1
                print(f"{input_jsonl}:{line_number}: failed checks: {', '.join(failures)}")
    return passed, failed, failure_counts


def parse_args():
    parser = argparse.ArgumentParser(description="Rule-based evaluator for lyric mutation model outputs.")
    parser.add_argument("--input_jsonl", required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    passed, failed, failure_counts = evaluate_jsonl(Path(args.input_jsonl))
    print(f"passed: {passed}")
    print(f"failed: {failed}")
    print("failure counts:")
    for failure, count in sorted(failure_counts.items()):
        print(f"  {failure}: {count}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
