# One-time setup of Applio (RVC v2 trainer, MIT license) into .\applio
# Applio's installer creates its own Python 3.12 env (applio\env) with CUDA 12.8 torch,
# so it never touches the .venv used by collect.py / clean.py.
# Run:  powershell -ExecutionPolicy Bypass -File .\setup_applio.ps1
$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
$app  = Join-Path $root "applio"

if (-not (Test-Path $app)) {
    git clone --depth 1 https://github.com/IAHispano/Applio.git $app
}
Push-Location $app
[Environment]::CurrentDirectory = $app  # so cmd/python resolve relative paths here too
try {
    if (-not (Test-Path ".\env\python.exe")) {
        # Installs Miniconda to %UserProfile%\Miniconda3 if missing, then builds .\env
        # Push-Location doesn't change the process cwd that cmd inherits, so cd explicitly
        # Full path: NoDefaultCurrentDirectoryInExePath=1 (set by some shells) blocks bare "run-install.bat"
        cmd /c "cd /d `"$app`" && `"$app\run-install.bat`" < nul"
        if (-not (Test-Path ".\env\python.exe")) { throw "Applio install failed - env\python.exe not created" }
    }
    # Pretrained HiFi-GAN weights, ContentVec embedder, RMVPE pitch model
    .\env\python.exe core.py prerequisites --pretraineds-hifigan --models --exe
    .\env\python.exe -c "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
} finally { Pop-Location }
