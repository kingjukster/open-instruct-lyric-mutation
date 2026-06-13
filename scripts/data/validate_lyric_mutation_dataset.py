import argparse
import json
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from open_instruct.lyric_mutation import DEFAULT_OPERATORS  # noqa: E402

ALLOWED_OPERATORS = set(DEFAULT_OPERATORS)


class ValidationReport:
    def __init__(self):
        self.raw_record_count = 0
        self.sft_record_count = 0
        self.invalid_operator_count = 0
        self.missing_field_count = 0
        self.sft_format_error_count = 0
        self.assistant_json_parse_error_count = 0
        self.json_parse_error_count = 0
        self.operator_frequency = Counter()
        self.length_buckets = Counter()

    @property
    def failed(self) -> bool:
        return any(
            [
                self.invalid_operator_count,
                self.missing_field_count,
                self.sft_format_error_count,
                self.assistant_json_parse_error_count,
                self.json_parse_error_count,
            ]
        )


def read_jsonl(path: Path, report: ValidationReport) -> list[tuple[int, dict]]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"{path}:{line_number}: invalid JSON: {e}")
                report.json_parse_error_count += 1
                continue
            if not isinstance(row, dict):
                print(f"{path}:{line_number}: record must be a JSON object")
                report.json_parse_error_count += 1
                continue
            rows.append((line_number, row))
    return rows


def is_non_empty_string_list(value) -> bool:
    return isinstance(value, list) and bool(value) and all(isinstance(item, str) and item.strip() for item in value)


def validate_span(span: dict, input_bar_count: int) -> bool:
    if not isinstance(span, dict):
        return False
    start = span.get("start")
    end = span.get("end")
    return isinstance(start, int) and isinstance(end, int) and 0 <= start <= end < input_bar_count


def validate_operator_list(operators, path: Path, line_number: int, field_name: str, report: ValidationReport) -> None:
    if not isinstance(operators, list):
        report.missing_field_count += 1
        print(f"{path}:{line_number}: {field_name} must be a list")
        return
    for operator in operators:
        if operator not in ALLOWED_OPERATORS:
            report.invalid_operator_count += 1
            print(f"{path}:{line_number}: invalid operator in {field_name}: {operator}")
        else:
            report.operator_frequency[operator] += 1


def validate_raw(raw_jsonl: Path, report: ValidationReport) -> None:
    required_fields = [
        "input_bars",
        "mutated_bars",
        "output_bars",
        "operators",
        "selected_spans",
        "mutation_plan",
        "persona",
        "target_emotion",
        "rhyme_density",
    ]
    for line_number, row in read_jsonl(raw_jsonl, report):
        report.raw_record_count += 1
        for field in required_fields:
            if field not in row:
                report.missing_field_count += 1
                print(f"{raw_jsonl}:{line_number}: missing field {field}")

        input_bars = row.get("input_bars")
        mutated_bars = row.get("mutated_bars")
        if not is_non_empty_string_list(input_bars):
            report.missing_field_count += 1
            print(f"{raw_jsonl}:{line_number}: input_bars must be a non-empty list of strings")
            input_bars = []
        if not is_non_empty_string_list(mutated_bars):
            report.missing_field_count += 1
            print(f"{raw_jsonl}:{line_number}: mutated_bars must be a non-empty list of strings")
            mutated_bars = []

        if row.get("output_bars") != len(mutated_bars):
            report.missing_field_count += 1
            print(f"{raw_jsonl}:{line_number}: output_bars does not equal len(mutated_bars)")

        validate_operator_list(row.get("operators"), raw_jsonl, line_number, "operators", report)
        validate_operator_list(row.get("mutation_plan"), raw_jsonl, line_number, "mutation_plan", report)
        if "operators_used" in row:
            validate_operator_list(row.get("operators_used"), raw_jsonl, line_number, "operators_used", report)

        spans = row.get("selected_spans")
        if not isinstance(spans, list) or not spans:
            report.missing_field_count += 1
            print(f"{raw_jsonl}:{line_number}: selected_spans must be a non-empty list")
        else:
            for span in spans:
                if not validate_span(span, len(input_bars)):
                    report.missing_field_count += 1
                    print(f"{raw_jsonl}:{line_number}: selected span is out of range: {span}")

        if input_bars and mutated_bars:
            report.length_buckets[f"{len(input_bars)}->{len(mutated_bars)}"] += 1


def validate_sft_messages(row: dict, path: Path, line_number: int, report: ValidationReport) -> dict | None:
    messages = row.get("messages")
    if not isinstance(messages, list) or len(messages) != 3:
        report.sft_format_error_count += 1
        print(f"{path}:{line_number}: messages must contain exactly system/user/assistant")
        return None
    roles = [message.get("role") if isinstance(message, dict) else None for message in messages]
    if roles != ["system", "user", "assistant"]:
        report.sft_format_error_count += 1
        print(f"{path}:{line_number}: expected system/user/assistant roles, got {roles}")
    for index, message in enumerate(messages):
        if (
            not isinstance(message, dict)
            or not isinstance(message.get("content"), str)
            or not message["content"].strip()
        ):
            report.sft_format_error_count += 1
            print(f"{path}:{line_number}: message {index} has empty content")
    try:
        return json.loads(messages[2]["content"])
    except (json.JSONDecodeError, TypeError, KeyError) as e:
        report.assistant_json_parse_error_count += 1
        print(f"{path}:{line_number}: assistant content is not valid JSON: {e}")
        return None


def validate_sft(sft_jsonl: Path, report: ValidationReport) -> None:
    for line_number, row in read_jsonl(sft_jsonl, report):
        report.sft_record_count += 1
        if "source" not in row:
            report.missing_field_count += 1
            print(f"{sft_jsonl}:{line_number}: missing source")
        assistant_payload = validate_sft_messages(row, sft_jsonl, line_number, report)
        if assistant_payload is None:
            continue
        for field in ["selected_spans", "mutation_plan", "mutated_bars"]:
            if field not in assistant_payload:
                report.sft_format_error_count += 1
                print(f"{sft_jsonl}:{line_number}: assistant JSON missing {field}")
        if not is_non_empty_string_list(assistant_payload.get("mutated_bars")):
            report.sft_format_error_count += 1
            print(f"{sft_jsonl}:{line_number}: assistant mutated_bars must be non-empty strings")
        validate_operator_list(
            assistant_payload.get("mutation_plan"), sft_jsonl, line_number, "assistant mutation_plan", report
        )


def print_report(report: ValidationReport) -> None:
    print(f"raw records: {report.raw_record_count}")
    print(f"SFT records: {report.sft_record_count}")
    print(f"invalid operator count: {report.invalid_operator_count}")
    print(f"missing field count: {report.missing_field_count}")
    print(f"SFT format error count: {report.sft_format_error_count}")
    print(f"assistant JSON parse error count: {report.assistant_json_parse_error_count}")
    print(f"JSON parse error count: {report.json_parse_error_count}")
    print("operator frequency:")
    for operator, count in sorted(report.operator_frequency.items()):
        print(f"  {operator}: {count}")
    print("length buckets:")
    for bucket, count in sorted(report.length_buckets.items()):
        print(f"  {bucket}: {count}")


def parse_args():
    parser = argparse.ArgumentParser(description="Validate lyric mutation raw and SFT JSONL datasets.")
    parser.add_argument("--raw_jsonl", default="data/raw_lyric_mutations.jsonl")
    parser.add_argument("--sft_jsonl", default="data/lyric_mutation_sft.jsonl")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = ValidationReport()
    validate_raw(Path(args.raw_jsonl), report)
    validate_sft(Path(args.sft_jsonl), report)
    print_report(report)
    return 1 if report.failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
