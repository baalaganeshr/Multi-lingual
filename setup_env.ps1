param(
    [string]$EnvPath = ".venv"
)

$python = Get-Command python -ErrorAction SilentlyContinue
if (-not $python) {
    throw "Python executable not found in PATH"
}

& $python.Source -m venv $EnvPath

$activate = Join-Path (Join-Path $EnvPath "Scripts") "Activate.ps1"
. $activate

pip install --upgrade pip
pip install -r requirements.txt

Write-Host "Environment ready in $EnvPath"
