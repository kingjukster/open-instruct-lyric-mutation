import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from open_instruct.lyric_mutation import build_sft_messages, example_from_record  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description="Convert lyric mutation examples to Open Instruct SFT JSONL.")
    parser.add_argument("--input_jsonl", required=True, help="Raw lyric mutation JSONL file.")
    parser.add_argument("--output_jsonl", required=True, help="Destination JSONL with messages rows.")
    parser.add_argument("--source", default="lyric_mutation", help="Value for the output source field.")
    return parser.parse_args()


def main():
    args = parse_args()
    input_path = Path(args.input_jsonl)
    output_path = Path(args.output_jsonl)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    converted = 0
    with input_path.open(encoding="utf-8") as input_file, output_path.open("w", encoding="utf-8") as output_file:
        for line_number, line in enumerate(input_file, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            example = example_from_record(record)
            output_record = {
                "id": record.get("id", f"lyric_mutation_{line_number}"),
                "messages": build_sft_messages(example),
                "source": record.get("source", args.source),
            }
            output_file.write(json.dumps(output_record, ensure_ascii=False) + "\n")
            converted += 1

    print(f"Wrote {converted} examples to {output_path}")


if __name__ == "__main__":
    main()
