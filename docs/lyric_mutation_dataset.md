# Controlled Lyric Mutation Dataset

This dataset trains a model to mutate short lyric sections in a controlled way. The task is not generic lyric
generation. Given input bars, output length controls, allowed mutation operators, persona controls, and
emotion/rhyme controls, the model should return structured JSON with selected spans, a mutation plan, and mutated
bars.

## Raw JSONL Schema

Each raw record is one JSON object per line:

```json
{
  "task": "mutate_lyrics",
  "input_bars": ["bar 1", "bar 2"],
  "output_bars": 4,
  "operators": ["specificity_boost", "persona_inject"],
  "preserve_meaning": "high",
  "persona": "Blacklight",
  "target_emotion": "guarded_reflective",
  "rhyme_density": "medium_high",
  "selected_spans": [{"start": 0, "end": 1, "reason": "why this span should mutate"}],
  "mutation_plan": ["specificity_boost", "persona_inject"],
  "operators_used": ["specificity_boost", "persona_inject"],
  "mutated_bars": ["bar 1", "bar 2", "bar 3", "bar 4"]
}
```

## SFT JSONL Schema

The SFT converter emits Open Instruct chat-format rows:

```json
{
  "id": "lyric_mutation_1",
  "messages": [
    {"role": "system", "content": "..."},
    {"role": "user", "content": "...input_bars, controls, operator specs, response schema..."},
    {"role": "assistant", "content": "{\"selected_spans\": [...], \"mutation_plan\": [...], \"mutated_bars\": [...]}"}
  ],
  "source": "lyric_mutation"
}
```

The assistant content is JSON encoded as a string so the model learns to produce parseable structured output.

## Allowed Operators

- `specificity_boost`
- `rhyme_scheme_extend`
- `setup_punchline`
- `persona_inject`
- `expand_narrative`

The code supports additional operators in `open_instruct/lyric_mutation.py`, but this MVP dataset currently uses the
five above.

## Dataset Flow

1. Create or edit raw records in `data/raw_lyric_mutations.jsonl`.
2. Convert raw records to SFT messages:

   ```powershell
   python scripts/data/create_lyric_mutation_data.py `
     --input_jsonl data/raw_lyric_mutations.jsonl `
     --output_jsonl data/lyric_mutation_sft.jsonl
   ```

3. Validate raw and SFT data:

   ```powershell
   python scripts/data/validate_lyric_mutation_dataset.py
   ```

4. Create train/eval splits:

   ```powershell
   python scripts/data/split_lyric_mutation_data.py `
     --input_jsonl data/lyric_mutation_sft.jsonl `
     --train_jsonl data/lyric_mutation_train.jsonl `
     --eval_jsonl data/lyric_mutation_eval.jsonl
   ```

5. Create a tiny overfit set:

   ```powershell
   python scripts/data/create_lyric_mutation_tiny.py `
     --input_jsonl data/lyric_mutation_train.jsonl `
     --output_jsonl data/lyric_mutation_tiny.jsonl `
     --n 20
   ```

## Recommended Local Training Approach

Run lyric-mutation training locally by default. The recommended baseline is local CUDA QLoRA on the RTX 5070-class
12 GB GPU: 4-bit quantization, bf16 mixed precision, bitsandbytes 8-bit optimizer state, local dataset cache,
single-process Accelerate, and short sequence lengths for fast iteration.

Start with a tiny local smoke run before a real QLoRA run. The goal is to prove that the dataset loads, tokenization
works, training starts, loss decreases, and the adapter saves without an OOM.

Suggested tiny local run:

- 20 examples
- 40 max steps
- QLoRA rank 16
- learning rate around `1e-4` to `2e-4`
- max sequence length 512
- gradient accumulation 4

Run preflight first:

```powershell
python scripts/train/preflight_lyric_mutation_training.py
```

Print the tiny training command without starting training:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/train/train_lyric_mutation_tiny.ps1
```

Start the tiny run only when preflight looks good:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/train/train_lyric_mutation_tiny.ps1 -Run
```

The tiny launcher uses `open_instruct/finetune.py` through local `accelerate launch`, `data/lyric_mutation_tiny.jsonl`,
4-bit QLoRA, bf16 mixed precision, `chat_template_name simple_chat`, and `outputs/lyric_mutation_tiny_local_qlora`.
It writes `command.txt`, `train.log`, and `run_summary.md` into the output directory.

Expected success signs:

- training loss decreases on the 20-example subset
- an adapter/checkpoint is saved under `outputs/lyric_mutation_tiny_overfit`
- held-out generation returns valid JSON
- `mutated_bars` length follows `controls.output_bars`

Do not judge lyric quality from the 20-example tiny overfit. Use it only to check training-loop health and format
obedience.

After that works, train the MVP split locally:

- train file: `data/lyric_mutation_train.jsonl`
- eval file: `data/lyric_mutation_eval.jsonl`
- QLoRA rank 16
- LoRA alpha 32
- LoRA dropout 0.05
- learning rate `1e-4`
- max sequence length 768
- gradient accumulation 4
- local dataset cache under `outputs/dataset_cache`
- save each epoch or capped max steps for fast iteration

Dry-run the full local command:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/train/train_lyric_mutation_local.ps1
```

Start the full local run:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/train/train_lyric_mutation_local.ps1 -Run
```

Because the dataset is small, watch eval loss closely. If eval loss worsens while training loss keeps improving, stop
earlier.

## Output Evaluation

Create held-out generations after a tiny run:

```powershell
python scripts/eval/run_lyric_mutation_test_prompts.py `
  --model_name_or_path Qwen/Qwen3-0.6B `
  --adapter_path outputs/lyric_mutation_tiny_local_qlora `
  --input_jsonl data/lyric_mutation_test_prompts.jsonl `
  --output_jsonl outputs/lyric_mutation_tiny_local_qlora/generated_test_outputs.jsonl `
  --summary_md outputs/lyric_mutation_tiny_local_qlora/generation_summary.md `
  --log_json outputs/lyric_mutation_tiny_local_qlora/generation_metrics.json
```

For a CPU-only search baseline that does not load a model, run the hybrid genetic/minimax search locally:

```powershell
python scripts/eval/run_lyric_mutation_hybrid_search.py `
  --input_jsonl data/lyric_mutation_test_prompts.jsonl `
  --output_jsonl outputs/lyric_mutation_hybrid/generated_test_outputs.jsonl `
  --summary_md outputs/lyric_mutation_hybrid/run_summary.md `
  --log_json outputs/lyric_mutation_hybrid/search_metrics.json
```

After generation, evaluate rule-based format obedience before using an LLM judge:

```powershell
python scripts/eval/evaluate_lyric_mutation_outputs.py `
  --input_jsonl outputs/lyric_mutation_tiny_local_qlora/generated_test_outputs.jsonl
```

Each generated-output row should include:

```json
{
  "input_bars": ["bar 1", "bar 2"],
  "controls": {
    "output_bars": 4,
    "operators": ["specificity_boost", "persona_inject"],
    "persona": "Blacklight"
  },
  "model_output": "{\"selected_spans\": [...], \"mutation_plan\": [...], \"mutated_bars\": [...]}"
}
```

The evaluator checks JSON parsing, output bar count, selected span range, allowed operators, non-empty bars, duplicate or
boilerplate bars, and excessive persona repetition.

## Hybrid Search Mode

The repo also supports a CPU-only hybrid search layer for lyric mutation candidates. This does not train a model. It wraps
candidate generation with:

- genetic search over mutation plans, selected spans, novelty, rhyme density, and persona strength
- recursive mutation for deeper local strategy changes
- minimax-style scoring where rule-based critics act as the minimizing player
- alpha-beta-style pruning so weak candidates stop receiving extra scoring work
- elite retention so the best candidates survive each generation

In the reusable implementation, see `open_instruct/lyric_mutation_search.py`. The RunPod Flash worker also has a
self-contained `mode = "hybrid"` path so the minimal worker can run without importing the full repo package.

Example direct payload control fields:

```json
{
  "mode": "hybrid",
  "input_bars": ["I keep a folded note inside my coat"],
  "controls": {
    "output_bars": 2,
    "operators": ["specificity_boost", "rhyme_scheme_extend", "setup_punchline"],
    "persona": "Blacklight",
    "target_emotion": "quiet_grief",
    "rhyme_density": "medium_high",
    "search_population_size": 10,
    "search_generations": 3,
    "search_elite_count": 3,
    "mutation_depth": 2,
    "candidate_budget": 30,
    "search_seed": 42
  }
}
```

The response metadata includes the best genome, per-generation score history, evaluated candidate count, pruned candidate
count, and the rule-based scorecard used by the minimax critics.

## Balancing Notes

Keep `output_bars` balanced across 2, 4, and 6 bar outputs if possible. If most examples are 4 bars, the model may
ignore shorter or longer output controls. Also keep operator combinations varied; otherwise the model may overuse the
most common plan even when controls request a narrower mutation.
