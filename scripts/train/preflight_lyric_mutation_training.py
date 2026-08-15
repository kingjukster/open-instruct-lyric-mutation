import argparse
import importlib
import json
import shutil
from pathlib import Path

REQUIRED_DATA_FILES = {
    "tiny": Path("data/lyric_mutation_tiny.jsonl"),
    "train": Path("data/lyric_mutation_train.jsonl"),
    "eval": Path("data/lyric_mutation_eval.jsonl"),
}


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {e}") from e
            rows.append(row)
    return rows


def validate_messages_row(row: dict, path: Path, line_number: int) -> list[str]:
    errors = []
    messages = row.get("messages")
    if not isinstance(messages, list) or len(messages) != 3:
        return [f"{path}:{line_number}: messages must contain exactly 3 messages"]
    roles = [message.get("role") if isinstance(message, dict) else None for message in messages]
    if roles != ["system", "user", "assistant"]:
        errors.append(f"{path}:{line_number}: expected system/user/assistant roles, got {roles}")
    for index, message in enumerate(messages):
        if (
            not isinstance(message, dict)
            or not isinstance(message.get("content"), str)
            or not message["content"].strip()
        ):
            errors.append(f"{path}:{line_number}: message {index} has empty content")
    try:
        assistant_payload = json.loads(messages[2]["content"])
    except (json.JSONDecodeError, TypeError, KeyError) as e:
        errors.append(f"{path}:{line_number}: assistant content is not valid JSON: {e}")
    else:
        for field in ["selected_spans", "mutation_plan", "mutated_bars"]:
            if field not in assistant_payload:
                errors.append(f"{path}:{line_number}: assistant JSON missing {field}")
    return errors


def import_status(module_name: str) -> str:
    try:
        importlib.import_module(module_name)
    except Exception as e:
        return f"missing ({e})"
    return "available"


def torch_cuda_status() -> str:
    try:
        torch = importlib.import_module("torch")
    except Exception as e:
        return f"torch unavailable ({e})"
    if not torch.cuda.is_available():
        return f"available=False, device_count={torch.cuda.device_count()}"
    return (
        f"available=True, device_count={torch.cuda.device_count()}, "
        f"device_name={torch.cuda.get_device_name(0)}, "
        f"torch={torch.__version__}, cuda={torch.version.cuda}, "
        f"bf16_supported={torch.cuda.is_bf16_supported()}"
    )


def recommended_command() -> str:
    return (
        "powershell -ExecutionPolicy Bypass -File scripts/train/train_lyric_mutation_tiny.ps1\n"
        "powershell -ExecutionPolicy Bypass -File scripts/train/train_lyric_mutation_tiny.ps1 -Run\n"
        "powershell -ExecutionPolicy Bypass -File scripts/train/train_lyric_mutation_local.ps1\n"
        "powershell -ExecutionPolicy Bypass -File scripts/train/train_lyric_mutation_local.ps1 -Run"
    )


def run_preflight(expected_tiny_count: int) -> int:
    errors = []
    for label, path in REQUIRED_DATA_FILES.items():
        if not path.exists():
            errors.append(f"missing {label} file: {path}")
            continue
        rows = read_jsonl(path)
        print(f"{label}: {len(rows)} records ({path})")
        if label == "tiny" and len(rows) != expected_tiny_count:
            errors.append(f"{path}: expected {expected_tiny_count} records, found {len(rows)}")
        for index, row in enumerate(rows, start=1):
            errors.extend(validate_messages_row(row, path, index))

    print("training package import status:")
    for module_name in ["torch", "transformers", "accelerate", "peft", "datasets"]:
        print(f"  {module_name}: {import_status(module_name)}")
    print(f"CUDA: {torch_cuda_status()}")
    print(f"accelerate executable: {shutil.which('accelerate') or 'not found on PATH'}")
    print("recommended commands:")
    print(recommended_command())

    if errors:
        print("preflight failed:")
        for error in errors:
            print(f"  {error}")
        return 1
    print("preflight passed")
    return 0


def parse_args():
    parser = argparse.ArgumentParser(description="Preflight checks for lyric mutation tiny-overfit training.")
    parser.add_argument("--expected_tiny_count", type=int, default=20)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    return run_preflight(args.expected_tiny_count)


if __name__ == "__main__":
    raise SystemExit(main())
