import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from runpod_flash_lyric_mutation_utils import (  # noqa: E402
    default_smoke_worker_path,
    eval_commands,
    invoke_smoke_worker,
    print_remote_plan,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run held-out lyric mutation eval on the open-instruct RunPod Flash worker."
    )
    parser.add_argument("--endpoint", default="open-instruct-lyric-mutation-smoke")
    parser.add_argument("--repo_dir", default="/workspace/open-instruct")
    parser.add_argument("--base_model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--adapter_path", default="outputs/lyric_mutation_tiny_overfit")
    parser.add_argument("--input_jsonl", default="data/lyric_mutation_test_prompts.jsonl")
    parser.add_argument("--output_jsonl", default="outputs/lyric_mutation_tiny_overfit/generated_test_outputs.jsonl")
    parser.add_argument("--smoke_worker", type=Path, default=default_smoke_worker_path())
    parser.add_argument("--timeout_seconds", type=int, default=1800)
    parser.add_argument("--dry_run", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    commands = eval_commands(args.base_model, args.adapter_path, args.input_jsonl, args.output_jsonl)
    print_remote_plan(args.endpoint, args.smoke_worker, args.repo_dir, commands)
    return invoke_smoke_worker(args.smoke_worker, args.repo_dir, commands, args.timeout_seconds, args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
