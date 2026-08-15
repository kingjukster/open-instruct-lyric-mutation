param(
    [switch]$Run,
    [string]$ModelNameOrPath = "Qwen/Qwen3-0.6B",
    [string]$TrainFile = "data/lyric_mutation_train.jsonl",
    [string]$OutputDir = "outputs/lyric_mutation_local_qlora",
    [int]$MaxSeqLength = 768,
    [int]$MaxTrainSteps = 300,
    [int]$GradientAccumulationSteps = 4
)

$ErrorActionPreference = "Stop"

$Launcher = Join-Path $PSScriptRoot "train_lyric_mutation_tiny.ps1"
$LauncherArgs = @(
    "-ModelNameOrPath", $ModelNameOrPath,
    "-TrainFile", $TrainFile,
    "-OutputDir", $OutputDir,
    "-MaxSeqLength", "$MaxSeqLength",
    "-MaxTrainSteps", "$MaxTrainSteps",
    "-GradientAccumulationSteps", "$GradientAccumulationSteps"
)

if ($Run) {
    $LauncherArgs += "-Run"
}

& powershell -ExecutionPolicy Bypass -File $Launcher @LauncherArgs
exit $LASTEXITCODE
