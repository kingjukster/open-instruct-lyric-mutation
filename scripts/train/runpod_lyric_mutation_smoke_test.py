import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from runpod_flash_lyric_mutation_utils import (  # noqa: E402
    default_smoke_worker_path,
    eval_commands,
    invoke_smoke_worker,
    print_remote_plan,
    tiny_train_command,
)


def build_commands(args: argparse.Namespace) -> list[str]:
    commands = ["python scripts/data/validate_lyric_mutation_dataset.py"]
    if not args.skip_train:
        commands.extend(
            [
                "python scripts/train/preflight_lyric_mutation_training.py",
                tiny_train_command(
                    base_model=args.base_model,
                    train_jsonl=args.train_jsonl,
                    output_dir=args.output_dir,
                    epochs=args.epochs,
                    learning_rate=args.learning_rate,
                    max_seq_length=args.max_seq_length,
                ),
            ]
        )
    if not args.skip_eval:
        commands.extend(
            eval_commands(
                base_model=args.base_model,
                adapter_path=args.output_dir,
                input_jsonl=args.input_jsonl,
                output_jsonl=args.generated_output_jsonl,
            )
        )
    return commands


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the lyric mutation tiny-overfit smoke workflow on the open-instruct RunPod Flash worker."
    )
    parser.add_argument("--endpoint", default="open-instruct-lyric-mutation-smoke")
    parser.add_argument("--repo_dir", default="/workspace/open-instruct")
    parser.add_argument("--base_model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--train_jsonl", default="data/lyric_mutation_tiny.jsonl")
    parser.add_argument("--output_dir", default="outputs/lyric_mutation_tiny_overfit")
    parser.add_argument("--input_jsonl", default="data/lyric_mutation_test_prompts.jsonl")
    parser.add_argument(
        "--generated_output_jsonl", default="outputs/lyric_mutation_tiny_overfit/generated_test_outputs.jsonl"
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--learning_rate", default="1e-4")
    parser.add_argument("--max_seq_length", type=int, default=1024)
    parser.add_argument("--smoke_worker", type=Path, default=default_smoke_worker_path())
    parser.add_argument("--timeout_seconds", type=int, default=5400)
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_eval", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    commands = build_commands(args)
    print_remote_plan(args.endpoint, args.smoke_worker, args.repo_dir, commands)
    return invoke_smoke_worker(args.smoke_worker, args.repo_dir, commands, args.timeout_seconds, args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
