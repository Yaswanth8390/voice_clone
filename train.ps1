# Train the narrator RVC model from dataset\narrator (built by clean.py).
# Tuned for RTX 3050 Laptop 4 GB: batch 4 + gradient checkpointing.
# Run:  powershell -ExecutionPolicy Bypass -File .\train.ps1 [-Epochs 300] [-Batch 4] [-Name narrator]
# Resumes automatically from the last checkpoint if re-run with the same -Name (omit -Fresh).
param(
    [string]$Name   = "narrator",
    [int]   $Epochs = 300,
    [int]   $Batch  = 4,
    [int]   $SaveEvery = 25,
    [switch]$Fresh
)
$ErrorActionPreference = "Stop"
$root    = $PSScriptRoot
$app     = Join-Path $root "applio"
$py      = Join-Path $app "env\python.exe"
$dataset = Join-Path $root "dataset\narrator"
$sr      = "40000"
$cores   = [Math]::Min([Environment]::ProcessorCount, 64)

if (-not (Test-Path $py))      { throw "Applio not set up. Run setup_applio.ps1 first." }
if (-not (Get-ChildItem $dataset -Filter *.wav -ErrorAction SilentlyContinue)) { throw "No clips in $dataset. Run clean.py first." }

Push-Location $app
[Environment]::CurrentDirectory = $app  # so cmd/python resolve relative paths here too
try {
    Write-Host "== 1/4 preprocess ==" -ForegroundColor Cyan
    & $py core.py preprocess --model-name $Name --dataset-path $dataset --sample-rate $sr --cpu-cores $cores `
        --cut-preprocess Automatic --chunk-len 3.0 --overlap-len 0.3 --normalization-mode post
    if ($LASTEXITCODE) { throw "preprocess failed" }

    Write-Host "== 2/4 extract pitch (RMVPE) + ContentVec features ==" -ForegroundColor Cyan
    & $py core.py extract --model-name $Name --f0-method rmvpe --gpu 0 --sample-rate $sr --cpu-cores $cores `
        --embedder-model contentvec --include-mutes 2
    if ($LASTEXITCODE) { throw "extract failed" }

    Write-Host "== 3/4 train ($Epochs epochs, batch $Batch) ==" -ForegroundColor Cyan
    $trainArgs = @("core.py","train","--model-name",$Name,"--sample-rate",$sr,"--vocoder","HiFi-GAN",
                   "--total-epoch",$Epochs,"--batch-size",$Batch,"--save-every-epoch",$SaveEvery,
                   "--gpu","0","--pretrained","--checkpointing","--index-algorithm","Auto")
    if ($Fresh) { $trainArgs += "--cleanup" }
    & $py @trainArgs
    if ($LASTEXITCODE) { throw "train failed" }

    Write-Host "== 4/4 build index ==" -ForegroundColor Cyan
    & $py core.py index --model-name $Name --index-algorithm Auto
    if ($LASTEXITCODE) { throw "index failed" }

    $out = Join-Path $root "models"; New-Item -ItemType Directory -Force $out | Out-Null
    Copy-Item "logs\$Name\*.pth","logs\$Name\*.index" $out -ErrorAction SilentlyContinue
    Write-Host "Done. Weights per $SaveEvery epochs + index copied to $out" -ForegroundColor Green
    Write-Host "Watch losses live with:  $py core.py tensorboard"
} finally { Pop-Location }
