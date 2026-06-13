import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from scripts.data.split_lyric_mutation_data import validate_sft_record  # noqa: E402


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
            validate_sft_record(row, path, line_number)
            rows.append(row)
    return rows


def write_tiny_subset(input_jsonl: Path, output_jsonl: Path, n: int) -> int:
    if n < 0:
        raise ValueError("--n must be non-negative")
    rows = read_jsonl(input_jsonl)
    tiny_rows = rows[:n]
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with output_jsonl.open("w", encoding="utf-8") as f:
        for row in tiny_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(tiny_rows)


def parse_args():
    parser = argparse.ArgumentParser(description="Create a tiny lyric mutation SFT subset for overfit tests.")
    parser.add_argument("--input_jsonl", default="data/lyric_mutation_train.jsonl")
    parser.add_argument("--output_jsonl", default="data/lyric_mutation_tiny.jsonl")
    parser.add_argument("--n", type=int, default=20)
    return parser.parse_args()


def main():
    args = parse_args()
    count = write_tiny_subset(Path(args.input_jsonl), Path(args.output_jsonl), args.n)
    print(f"wrote: {count} {args.output_jsonl}")


if __name__ == "__main__":
    main()
