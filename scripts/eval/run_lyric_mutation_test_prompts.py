import argparse
import importlib
import json
import sys
from dataclasses import asdict
from pathlib import Path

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


def load_model(model_name_or_path: str, adapter_path: str | None):
    torch = importlib.import_module("torch")
    transformers = importlib.import_module("transformers")

    tokenizer = transformers.AutoTokenizer.from_pretrained(model_name_or_path)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        torch_dtype=torch.float16 if torch.cuda.is_available() else None,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    if adapter_path:
        peft = importlib.import_module("peft")

        model = peft.PeftModel.from_pretrained(model, adapter_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.eval()
    return tokenizer, model


def generate_outputs(args) -> int:
    torch = importlib.import_module("torch")

    prompt_rows = read_prompt_rows(Path(args.input_jsonl))
    tokenizer, model = load_model(args.model_name_or_path, args.adapter_path)

    output_path = Path(args.output_jsonl)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as output_file:
        for row in prompt_rows:
            request = request_from_row(row)
            prompt = format_prompt(request)
            encoded = tokenizer(prompt, return_tensors="pt")
            encoded = {key: value.to(model.device) for key, value in encoded.items()}
            with torch.no_grad():
                generated = model.generate(
                    **encoded,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=args.temperature > 0,
                    temperature=args.temperature if args.temperature > 0 else None,
                    top_p=args.top_p,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            new_tokens = generated[0][encoded["input_ids"].shape[-1] :]
            model_output = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            output_file.write(
                json.dumps(
                    {
                        "input_bars": request.input_bars,
                        "controls": asdict(request.controls),
                        "model_output": model_output,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    print(f"wrote generated outputs: {output_path}")
    return 0


def parse_args():
    parser = argparse.ArgumentParser(description="Run held-out lyric mutation prompts against a model/adapter.")
    parser.add_argument("--model_name_or_path", default="EleutherAI/pythia-14m")
    parser.add_argument("--adapter_path", default=None)
    parser.add_argument("--input_jsonl", default="data/lyric_mutation_test_prompts.jsonl")
    parser.add_argument("--output_jsonl", default="outputs/lyric_mutation_tiny_overfit/generated_test_outputs.jsonl")
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=0.95)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    return generate_outputs(args)


if __name__ == "__main__":
    raise SystemExit(main())
