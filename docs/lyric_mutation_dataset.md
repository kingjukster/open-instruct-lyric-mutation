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

## Recommended Training Approach

Start with a tiny overfit run before a real LoRA run. The goal is to prove that the dataset loads, tokenization works,
training starts, loss decreases, and the adapter saves.

Suggested tiny run:

- 20 examples
- 3-5 epochs
- LoRA rank 8 or 16
- learning rate around `1e-4` to `2e-4`
- max sequence length 1024 or 2048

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

The tiny launcher uses `open_instruct/finetune.py` through `accelerate launch`, `data/lyric_mutation_tiny.jsonl`, LoRA,
`chat_template_name simple_chat`, and `outputs/lyric_mutation_tiny_overfit`.

Expected success signs:

- training loss decreases on the 20-example subset
- an adapter/checkpoint is saved under `outputs/lyric_mutation_tiny_overfit`
- held-out generation returns valid JSON
- `mutated_bars` length follows `controls.output_bars`

Do not judge lyric quality from the 20-example tiny overfit. Use it only to check training-loop health and format
obedience.

After that works, train the MVP split:

- train file: `data/lyric_mutation_train.jsonl`
- eval file: `data/lyric_mutation_eval.jsonl`
- LoRA rank 16
- LoRA alpha 32
- LoRA dropout 0.05
- learning rate `1e-4`
- 5-10 epochs
- max sequence length 2048
- save each epoch

Because the dataset is small, watch eval loss closely. If eval loss worsens while training loss keeps improving, stop
earlier.

## Output Evaluation

Create held-out generations after a tiny run:

```powershell
python scripts/eval/run_lyric_mutation_test_prompts.py `
  --model_name_or_path EleutherAI/pythia-14m `
  --adapter_path outputs/lyric_mutation_tiny_overfit `
  --input_jsonl data/lyric_mutation_test_prompts.jsonl `
  --output_jsonl outputs/lyric_mutation_tiny_overfit/generated_test_outputs.jsonl
```

After generation, evaluate rule-based format obedience before using an LLM judge:

```powershell
python scripts/eval/evaluate_lyric_mutation_outputs.py `
  --input_jsonl outputs/lyric_mutation_tiny_overfit/generated_test_outputs.jsonl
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

## Balancing Notes

Keep `output_bars` balanced across 2, 4, and 6 bar outputs if possible. If most examples are 4 bars, the model may
ignore shorter or longer output controls. Also keep operator combinations varied; otherwise the model may overuse the
most common plan even when controls request a narrower mutation.
