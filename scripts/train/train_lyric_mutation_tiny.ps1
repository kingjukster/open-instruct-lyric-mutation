param(
    [switch]$Run,
    [string]$ModelNameOrPath = "Qwen/Qwen3-0.6B",
    [string]$TrainFile = "data/lyric_mutation_tiny.jsonl",
    [string]$OutputDir = "outputs/lyric_mutation_tiny_local_qlora",
    [int]$MaxSeqLength = 512,
    [int]$MaxTrainSteps = 40,
    [int]$GradientAccumulationSteps = 4
)

$ErrorActionPreference = "Stop"

$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..")
Set-Location $RepoRoot

$env:PYTHONPATH = "$RepoRoot;$env:PYTHONPATH"
$env:PYTHONUTF8 = "1"
$env:HF_HUB_DISABLE_XET = "1"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$env:CUDA_MODULE_LOADING = "LAZY"
$env:TORCH_ALLOW_TF32_CUBLAS_OVERRIDE = "1"

$NumProcesses = 1
$PerDeviceTrainBatchSize = 1
$LearningRate = "1e-4"
$LoraRank = 16
$LoraAlpha = 32
$LoraDropout = 0.05
$PreprocessingWorkers = 6

New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null
$LogPath = Join-Path $OutputDir "train.log"
$CommandPath = Join-Path $OutputDir "command.txt"
$SummaryPath = Join-Path $OutputDir "run_summary.md"

$TrainArgs = @(
    "launch",
    "--num_processes", "$NumProcesses",
    "--mixed_precision", "bf16",
    "open_instruct/finetune.py",
    "--model_name_or_path", $ModelNameOrPath,
    "--model_revision", "main",
    "--tokenizer_name", $ModelNameOrPath,
    "--use_lora",
    "--use_qlora",
    "--use_8bit_optimizer",
    "--lora_rank", "$LoraRank",
    "--lora_alpha", "$LoraAlpha",
    "--lora_dropout", "$LoraDropout",
    "--dataset_mixer_list", $TrainFile, "1.0",
    "--dataset_mixer_list_splits", "train",
    "--dataset_transform_fn", "sft_tulu_tokenize_and_truncate_v1", "sft_tulu_filter_v1",
    "--dataset_cache_mode", "local",
    "--dataset_local_cache_dir", "outputs/dataset_cache",
    "--chat_template_name", "simple_chat",
    "--max_seq_length", "$MaxSeqLength",
    "--preprocessing_num_workers", "$PreprocessingWorkers",
    "--per_device_train_batch_size", "$PerDeviceTrainBatchSize",
    "--gradient_accumulation_steps", "$GradientAccumulationSteps",
    "--learning_rate", $LearningRate,
    "--lr_scheduler_type", "linear",
    "--warmup_ratio", "0.03",
    "--weight_decay", "0.0",
    "--max_train_steps", "$MaxTrainSteps",
    "--output_dir", $OutputDir,
    "--logging_steps", "1",
    "--checkpointing_steps", "epoch",
    "--keep_last_n_checkpoints", "1",
    "--gradient_checkpointing",
    "--low_cpu_mem_usage",
    "--add_bos",
    "--seed", "42"
)

$CommandText = "accelerate $($TrainArgs -join ' ')"
Set-Content -Path $CommandPath -Value $CommandText -Encoding utf8

Write-Host "Local lyric mutation QLoRA command:"
Write-Host $CommandText

if (-not $Run) {
    Write-Host ""
    Write-Host "Dry run only. Re-run with -Run to start local CUDA training."
    exit 0
}

if (-not (Test-Path $TrainFile)) {
    throw "Training file not found: $TrainFile"
}

$StartTime = Get-Date
$StartIso = $StartTime.ToString("o")
$GpuStart = ""
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    $GpuStart = nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
}

Set-Content -Path $SummaryPath -Encoding utf8 -Value @"
# Lyric Mutation Local QLoRA Run

- start_time: $StartIso
- model_name_or_path: $ModelNameOrPath
- train_file: $TrainFile
- output_dir: $OutputDir
- max_seq_length: $MaxSeqLength
- max_train_steps: $MaxTrainSteps
- gradient_accumulation_steps: $GradientAccumulationSteps
- quantization: 4-bit QLoRA, bf16 compute
- optimizer: bitsandbytes AdamW with 8-bit optimizer state
- gpu_start: $GpuStart
- command_file: $CommandPath
- log_file: $LogPath
"@

& accelerate @TrainArgs 2>&1 | Tee-Object -FilePath $LogPath
$ExitCode = $LASTEXITCODE

$EndTime = Get-Date
$Elapsed = $EndTime - $StartTime
$GpuEnd = ""
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    $GpuEnd = nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
}

Add-Content -Path $SummaryPath -Encoding utf8 -Value @"

## Result

- end_time: $($EndTime.ToString("o"))
- total_wall_time_seconds: $([math]::Round($Elapsed.TotalSeconds, 2))
- exit_code: $ExitCode
- gpu_end: $GpuEnd
"@

exit $ExitCode
