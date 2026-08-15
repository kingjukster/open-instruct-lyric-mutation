# Lyric Mutation RunPod Smoke Workflow

This is a legacy remote smoke workflow. Prefer the local CUDA path in `docs/lyric_mutation_dataset.md` unless you
explicitly need a RunPod/Flash fallback. Local training and generation are the default for this workspace and should be
optimized for the RTX 5070-class 12 GB GPU.

The remote fallback uses a RunPod Flash worker that lives in a minimal Flash project inside this repo:

```text
C:\Users\kingj\projects\olmo\open-instruct\runpod_flash_lyric_mutation\worker.py
```

The endpoint name is:

```text
open-instruct-lyric-mutation-smoke
```

## Requirements

Install and authenticate RunPod Flash:

```powershell
pip install runpod-flash
flash login
```

Deploy with the helper script from the open-instruct repo root:

```powershell
cd C:\Users\kingj\projects\olmo\open-instruct
.\scripts\train\deploy_lyric_mutation_flash_worker.ps1
```

Or deploy directly from the minimal Flash project:

```powershell
cd C:\Users\kingj\projects\olmo\open-instruct\runpod_flash_lyric_mutation
flash deploy --python-version 3.12
```

Do not run `flash deploy` from `C:\Users\kingj\projects\olmo\open-instruct`. RunPod Flash scans and imports too much of
the full training repo from there, including local Torch and dataset helper modules. The minimal Flash project only
packages the worker.

The remote worker runs commands from:

```text
/workspace/open-instruct
```

Override that with `--repo_dir` if the remote repo path is different.

## Request Payloads

The worker accepts both wrapped and direct job config shapes. Replace `<ENDPOINT_ID>` and `<RUNPOD_API_KEY>` with your
RunPod values.

Wrapped `job_config`:

```powershell
$headers = @{ Authorization = "Bearer <RUNPOD_API_KEY>" }
$body = @{
  input = @{
    job_config = @{
      mode = "direct"
      input_bars = @(
        "bar one goes here"
        "bar two goes here"
      )
      controls = @{
        mutation_count = 1
        intensity = "medium"
      }
    }
  }
} | ConvertTo-Json -Depth 8

Invoke-RestMethod `
  -Method Post `
  -Uri "https://api.runpod.ai/v2/<ENDPOINT_ID>/runsync" `
  -Headers $headers `
  -ContentType "application/json" `
  -Body $body
```

Direct job config:

```powershell
$headers = @{ Authorization = "Bearer <RUNPOD_API_KEY>" }
$body = @{
  input = @{
    mode = "direct"
    input_bars = @(
      "bar one goes here"
      "bar two goes here"
    )
    controls = @{
      mutation_count = 1
      intensity = "medium"
    }
  }
} | ConvertTo-Json -Depth 8

Invoke-RestMethod `
  -Method Post `
  -Uri "https://api.runpod.ai/v2/<ENDPOINT_ID>/runsync" `
  -Headers $headers `
  -ContentType "application/json" `
  -Body $body
```

Debug regression:

```powershell
$headers = @{ Authorization = "Bearer <RUNPOD_API_KEY>" }
$body = @{
  input = @{
    debug = $true
    run_regression = $true
  }
} | ConvertTo-Json -Depth 8

Invoke-RestMethod `
  -Method Post `
  -Uri "https://api.runpod.ai/v2/<ENDPOINT_ID>/runsync" `
  -Headers $headers `
  -ContentType "application/json" `
  -Body $body
```

`mode = "direct"` uses the deterministic fallback engine. `mode = "hybrid"` runs a CPU-only genetic search over the
deterministic engine, using recursive mutation, minimax-style critic scoring, alpha-beta-style pruning, and elite
retention to keep the best candidate. `mode = "adapter"` is reserved for the trained adapter path and currently returns a
clear `not_configured` response until adapter generation is wired in.

Optional hybrid controls:

```json
{
  "search_population_size": 10,
  "search_generations": 3,
  "search_elite_count": 3,
  "mutation_depth": 2,
  "candidate_budget": 30,
  "search_seed": 42
}
```

## Dry Run

Print the remote commands without submitting:

```powershell
python scripts/train/runpod_lyric_mutation_smoke_test.py `
  --base_model Qwen/Qwen3-0.6B `
  --dry_run
```

## Tiny Training

Submit only the tiny-overfit training step:

```powershell
python scripts/train/runpod_train_lyric_mutation_tiny.py `
  --base_model Qwen/Qwen3-0.6B
```

This remotely runs:

```text
python scripts/data/validate_lyric_mutation_dataset.py
python scripts/train/preflight_lyric_mutation_training.py
accelerate launch ... open_instruct/finetune.py ... data/lyric_mutation_tiny.jsonl ...
```

The expected remote adapter/checkpoint directory is:

```text
outputs/lyric_mutation_tiny_overfit
```

## Held-Out Evaluation

After the adapter exists, run generation and rule-based evaluation:

```powershell
python scripts/eval/runpod_eval_lyric_mutation_tiny.py `
  --base_model Qwen/Qwen3-0.6B
```

This writes:

```text
outputs/lyric_mutation_tiny_overfit/generated_test_outputs.jsonl
```

Then it runs:

```text
python scripts/eval/evaluate_lyric_mutation_outputs.py --input_jsonl outputs/lyric_mutation_tiny_overfit/generated_test_outputs.jsonl
```

## Combined Smoke

Run validation, tiny training, generation, and rule-based evaluation in one remote job:

```powershell
python scripts/train/runpod_lyric_mutation_smoke_test.py `
  --base_model Qwen/Qwen3-0.6B
```

Use `--skip_train` or `--skip_eval` to run only part of the workflow.

## Success Signs

- remote job starts on `open-instruct-lyric-mutation-smoke`
- loss logs appear during tiny-overfit training
- adapter/checkpoint files are saved under `outputs/lyric_mutation_tiny_overfit`
- `generated_test_outputs.jsonl` exists
- evaluator reports mostly valid JSON and correct `mutated_bars` counts

Do not judge lyric quality from this 20-example run. This is only a training-loop and format-obedience smoke test.
