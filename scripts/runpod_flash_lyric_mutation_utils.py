import json
import shlex
import subprocess
import sys
from pathlib import Path


def default_smoke_worker_path() -> Path:
    return Path(__file__).resolve().parents[1] / "runpod_flash_lyric_mutation" / "worker.py"


def flash_project_root(worker_path: Path) -> Path:
    for parent in [worker_path.resolve().parent, *worker_path.resolve().parents]:
        if (parent / ".flash_root").exists():
            return parent
    for parent in [worker_path.resolve().parent, *worker_path.resolve().parents]:
        if (parent / "pyproject.toml").exists() or (parent / ".git").exists():
            return parent
    return worker_path.resolve().parent


def shell_join(parts: list[str]) -> str:
    return " ".join(shlex.quote(str(part)) for part in parts)


def tiny_train_command(
    base_model: str, train_jsonl: str, output_dir: str, epochs: int, learning_rate: str, max_seq_length: int
) -> str:
    return shell_join(
        [
            "accelerate",
            "launch",
            "--mixed_precision",
            "bf16",
            "--num_processes",
            "1",
            "open_instruct/finetune.py",
            "--model_name_or_path",
            base_model,
            "--model_revision",
            "main",
            "--tokenizer_name",
            base_model,
            "--use_lora",
            "--lora_rank",
            "16",
            "--lora_alpha",
            "32",
            "--lora_dropout",
            "0.05",
            "--dataset_mixer_list",
            train_jsonl,
            "1.0",
            "--dataset_mixer_list_splits",
            "train",
            "--dataset_transform_fn",
            "sft_tulu_tokenize_and_truncate_v1",
            "sft_tulu_filter_v1",
            "--dataset_skip_cache",
            "--chat_template_name",
            "tulu",
            "--max_seq_length",
            str(max_seq_length),
            "--preprocessing_num_workers",
            "1",
            "--per_device_train_batch_size",
            "1",
            "--gradient_accumulation_steps",
            "4",
            "--learning_rate",
            learning_rate,
            "--lr_scheduler_type",
            "linear",
            "--warmup_ratio",
            "0.03",
            "--weight_decay",
            "0.0",
            "--num_train_epochs",
            str(epochs),
            "--output_dir",
            output_dir,
            "--logging_steps",
            "1",
            "--checkpointing_steps",
            "epoch",
            "--keep_last_n_checkpoints",
            "1",
            "--add_bos",
            "--seed",
            "42",
            "--push_to_hub",
            "false",
            "--try_launch_beaker_eval_jobs",
            "false",
        ]
    )


def eval_commands(base_model: str, adapter_path: str, input_jsonl: str, output_jsonl: str) -> list[str]:
    return [
        shell_join(
            [
                "python",
                "scripts/eval/run_lyric_mutation_test_prompts.py",
                "--model_name_or_path",
                base_model,
                "--adapter_path",
                adapter_path,
                "--input_jsonl",
                input_jsonl,
                "--output_jsonl",
                output_jsonl,
            ]
        ),
        shell_join(["python", "scripts/eval/evaluate_lyric_mutation_outputs.py", "--input_jsonl", output_jsonl]),
    ]


def print_remote_plan(endpoint: str, smoke_worker: Path, repo_dir: str, commands: list[str]) -> None:
    print(f"Using RunPod Flash endpoint: {endpoint}")
    print(f"Worker file: {smoke_worker}")
    print(f"Flash project root: {flash_project_root(smoke_worker)}")
    print(f"Remote repo dir: {repo_dir}")
    print(
        "If the endpoint is not deployed, run `flash deploy --python-version 3.12` from the Flash project root above."
    )
    print("Remote commands:")
    for command in commands:
        print(f"  {command}")


def invoke_smoke_worker(smoke_worker: Path, repo_dir: str, commands: list[str], timeout_seconds: int, dry_run: bool):
    if not smoke_worker.exists():
        raise FileNotFoundError(f"Smoke worker not found: {smoke_worker}")
    args = [
        sys.executable,
        str(smoke_worker),
        "--repo-dir",
        repo_dir,
        "--commands-json",
        json.dumps(commands),
        "--timeout-seconds",
        str(timeout_seconds),
    ]
    if dry_run:
        args.append("--dry-run")
    print("Local Flash invocation:")
    print(shell_join(args))
    if dry_run:
        return 0
    completed = subprocess.run(args, check=False, cwd=flash_project_root(smoke_worker))
    return completed.returncode
