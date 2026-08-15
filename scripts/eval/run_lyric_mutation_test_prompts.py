import argparse
import importlib
import json
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from open_instruct.lyric_mutation import (  # noqa: E402
    LyricMutationRequest,
    MutationControls,
    build_system_prompt,
    build_user_prompt,
    validate_operators,
)


def read_prompt_rows(path: Path) -> list[dict]:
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


def request_from_row(row: dict) -> LyricMutationRequest:
    controls = row.get("controls", {})
    operators = validate_operators(controls.get("operators", []))
    return LyricMutationRequest(
        input_bars=row["input_bars"],
        controls=MutationControls(
            output_bars=int(controls.get("output_bars", 4)),
            operators=operators,
            preserve_meaning=controls.get("preserve_meaning", "high"),
            persona=controls.get("persona"),
            target_emotion=controls.get("target_emotion"),
            rhyme_density=controls.get("rhyme_density", "medium"),
            novelty=controls.get("novelty", "medium"),
        ),
        surrounding_context=row.get("surrounding_context", []),
    )


def format_prompt(request: LyricMutationRequest) -> str:
    return f"System: {build_system_prompt()}\n\nUser: {build_user_prompt(request)}\n\nAssistant:"


def configure_local_torch(torch: Any) -> None:
    if not torch.cuda.is_available():
        return
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True


def resolve_torch_dtype(torch: Any, dtype_name: str):
    if dtype_name == "auto":
        return torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    if dtype_name == "bf16":
        return torch.bfloat16
    if dtype_name == "fp16":
        return torch.float16
    if dtype_name == "fp32":
        return torch.float32
    raise ValueError(f"unsupported torch dtype: {dtype_name}")


def first_model_device(model: Any):
    return next(model.parameters()).device


def cuda_peak_vram_mb(torch: Any) -> float:
    if not torch.cuda.is_available():
        return 0.0
    return round(torch.cuda.max_memory_allocated() / 1024 / 1024, 2)


def load_model(args):
    torch = importlib.import_module("torch")
    transformers = importlib.import_module("transformers")
    configure_local_torch(torch)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    if args.load_in_4bit and not torch.cuda.is_available():
        raise RuntimeError("4-bit local generation requires CUDA. Re-run with --no_load_in_4bit for CPU generation.")

    load_started = time.perf_counter()
    dtype = resolve_torch_dtype(torch, args.torch_dtype)
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model_name_or_path)
    model_kwargs = {}
    if torch.cuda.is_available():
        model_kwargs["device_map"] = "auto"
        model_kwargs["torch_dtype"] = dtype
    if args.load_in_4bit:
        model_kwargs["quantization_config"] = transformers.BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

    model = transformers.AutoModelForCausalLM.from_pretrained(args.model_name_or_path, **model_kwargs)
    if args.adapter_path:
        peft = importlib.import_module("peft")
        model = peft.PeftModel.from_pretrained(model, args.adapter_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = True
    model.eval()
    load_seconds = time.perf_counter() - load_started
    return tokenizer, model, load_seconds, torch


def synchronize_cuda(torch: Any) -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def generate_outputs(args) -> int:
    started_at = datetime.now(timezone.utc)
    prompt_rows = read_prompt_rows(Path(args.input_jsonl))
    tokenizer, model, load_seconds, torch = load_model(args)
    model_device = first_model_device(model)

    output_path = Path(args.output_jsonl)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    total_generation_seconds = 0.0
    total_generated_tokens = 0

    with output_path.open("w", encoding="utf-8") as output_file:
        for row in prompt_rows:
            request = request_from_row(row)
            prompt = format_prompt(request)
            encoded = tokenizer(prompt, return_tensors="pt")
            encoded = {key: value.to(model_device) for key, value in encoded.items()}
            synchronize_cuda(torch)
            generation_started = time.perf_counter()
            with torch.inference_mode():
                generated = model.generate(
                    **encoded,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=args.temperature > 0,
                    temperature=args.temperature if args.temperature > 0 else None,
                    top_p=args.top_p,
                    use_cache=True,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            synchronize_cuda(torch)
            generation_seconds = time.perf_counter() - generation_started
            new_tokens = generated[0][encoded["input_ids"].shape[-1] :]
            generated_token_count = int(new_tokens.shape[-1])
            total_generation_seconds += generation_seconds
            total_generated_tokens += generated_token_count
            model_output = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            output_file.write(
                json.dumps(
                    {
                        "input_bars": request.input_bars,
                        "controls": asdict(request.controls),
                        "model_output": model_output,
                        "generation_seconds": round(generation_seconds, 4),
                        "generated_tokens": generated_token_count,
                        "tokens_per_second": round(generated_token_count / max(generation_seconds, 1e-9), 2),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    ended_at = datetime.now(timezone.utc)
    summary = {
        "started_at": started_at.isoformat(),
        "ended_at": ended_at.isoformat(),
        "model_name_or_path": args.model_name_or_path,
        "adapter_path": args.adapter_path,
        "input_jsonl": args.input_jsonl,
        "output_jsonl": args.output_jsonl,
        "load_in_4bit": args.load_in_4bit,
        "torch_dtype": args.torch_dtype,
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "prompt_count": len(prompt_rows),
        "model_load_seconds": round(load_seconds, 4),
        "generation_seconds": round(total_generation_seconds, 4),
        "generated_tokens": total_generated_tokens,
        "tokens_per_second": round(total_generated_tokens / max(total_generation_seconds, 1e-9), 2),
        "peak_vram_mb": cuda_peak_vram_mb(torch),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
    }
    write_generation_summary(args, summary)
    print(f"wrote generated outputs: {output_path}")
    print(f"generation tokens/sec: {summary['tokens_per_second']}")
    print(f"peak VRAM MB: {summary['peak_vram_mb']}")
    return 0


def write_generation_summary(args, summary: dict[str, Any]) -> None:
    if args.log_json:
        log_path = Path(args.log_json)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if args.summary_md:
        summary_path = Path(args.summary_md)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        lines = ["# Lyric Mutation Local Generation", ""]
        for key, value in summary.items():
            lines.append(f"- {key}: {value}")
        summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args():
    parser = argparse.ArgumentParser(description="Run held-out lyric mutation prompts against a local model/adapter.")
    parser.add_argument("--model_name_or_path", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--adapter_path", default=None)
    parser.add_argument("--input_jsonl", default="data/lyric_mutation_test_prompts.jsonl")
    parser.add_argument("--output_jsonl", default="outputs/lyric_mutation_local/generated_test_outputs.jsonl")
    parser.add_argument("--summary_md", default="outputs/lyric_mutation_local/generation_summary.md")
    parser.add_argument("--log_json", default="outputs/lyric_mutation_local/generation_metrics.json")
    parser.add_argument("--max_new_tokens", type=int, default=384)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--torch_dtype", choices=["auto", "bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--load_in_4bit", action="store_true", default=True)
    parser.add_argument("--no_load_in_4bit", action="store_false", dest="load_in_4bit")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    return generate_outputs(args)


if __name__ == "__main__":
    raise SystemExit(main())
