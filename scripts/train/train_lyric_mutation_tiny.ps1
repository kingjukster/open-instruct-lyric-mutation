param(
    [switch]$Run
)

$ErrorActionPreference = "Stop"

# Edit these first when moving beyond the tiny-overfit smoke test.
$ModelNameOrPath = "EleutherAI/pythia-14m"
$TokenizerName = $ModelNameOrPath
$TrainFile = "data/lyric_mutation_tiny.jsonl"
$OutputDir = "outputs/lyric_mutation_tiny_overfit"
$MaxSeqLength = 1024

$NumProcesses = 1
$PerDeviceTrainBatchSize = 1
$GradientAccumulationSteps = 4
$NumTrainEpochs = 5
$LearningRate = "1e-4"
$LoraRank = 16
$LoraAlpha = 32
$LoraDropout = 0.05

$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..")
Set-Location $RepoRoot
$env:PYTHONPATH = "$RepoRoot;$env:PYTHONPATH"

$TrainArgs = @(
    "launch",
    "--num_processes", "$NumProcesses",
    "open_instruct/finetune.py",
    "--model_name_or_path", $ModelNameOrPath,
    "--model_revision", "main",
    "--tokenizer_name", $TokenizerName,
    "--use_lora",
    "--lora_rank", "$LoraRank",
    "--lora_alpha", "$LoraAlpha",
    "--lora_dropout", "$LoraDropout",
    "--dataset_mixer_list", $TrainFile, "1.0",
    "--dataset_mixer_list_splits", "train",
    "--dataset_transform_fn", "sft_tulu_tokenize_and_truncate_v1", "sft_tulu_filter_v1",
    "--dataset_skip_cache",
    "--chat_template_name", "simple_chat",
    "--max_seq_length", "$MaxSeqLength",
    "--preprocessing_num_workers", "1",
    "--per_device_train_batch_size", "$PerDeviceTrainBatchSize",
    "--gradient_accumulation_steps", "$GradientAccumulationSteps",
    "--learning_rate", $LearningRate,
    "--lr_scheduler_type", "linear",
    "--warmup_ratio", "0.03",
    "--weight_decay", "0.0",
    "--num_train_epochs", "$NumTrainEpochs",
    "--output_dir", $OutputDir,
    "--logging_steps", "1",
    "--checkpointing_steps", "epoch",
    "--keep_last_n_checkpoints", "1",
    "--add_bos",
    "--seed", "42"
)

Write-Host "Tiny lyric mutation overfit command:"
Write-Host "accelerate $($TrainArgs -join ' ')"

if (-not $Run) {
    Write-Host ""
    Write-Host "Dry run only. Re-run with -Run to start training."
    exit 0
}

if (-not (Test-Path $TrainFile)) {
    throw "Training file not found: $TrainFile"
}

New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null
& accelerate @TrainArgs
