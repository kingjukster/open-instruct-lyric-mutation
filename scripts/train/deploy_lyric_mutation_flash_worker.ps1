$ErrorActionPreference = "Stop"

$workerDir = Resolve-Path (Join-Path $PSScriptRoot "..\..\runpod_flash_lyric_mutation")

Push-Location $workerDir
try {
    $env:PYTHONIOENCODING = "utf-8"
    $env:PYTHONUTF8 = "1"
    flash deploy --python-version 3.12
}
finally {
    Pop-Location
}
