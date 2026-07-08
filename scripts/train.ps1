param(
    [ValidateSet("smoke", "default")]
    [string]$Mode = "smoke"
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$Project = Split-Path -Parent $PSScriptRoot
$Python = "python"
$Config = Join-Path $Project "configs\$Mode.yaml"
$Transactions = Join-Path $Project "data\raw\transactions_train.csv"
$Articles = Join-Path $Project "data\raw\articles.csv"
$Customers = Join-Path $Project "data\raw\customers.csv"

function Invoke-Checked {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Executable,
        [Parameter(ValueFromRemainingArguments = $true)]
        [string[]]$Arguments
    )

    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed with exit code ${LASTEXITCODE}: $Executable $($Arguments -join ' ')"
    }
}

Write-Host ""
Write-Host "=== H&M Fashion Recommender Training ===" -ForegroundColor Cyan
Write-Host "Mode: $Mode"
Write-Host "Project: $Project"
if ($Mode -eq "default") {
    Write-Host "Full dataset mode can spend several minutes reading and preprocessing CSV files before epoch progress appears." -ForegroundColor Yellow
}
Write-Host ""

Push-Location $Project
try {
    Write-Host "Checking GPU..." -ForegroundColor Cyan
    Invoke-Checked $Python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')"
    Write-Host ""

    if (-not ((Test-Path $Transactions) -and (Test-Path $Articles) -and (Test-Path $Customers))) {
        Write-Host "CSV dataset was not found. Creating demo dataset in data/raw..." -ForegroundColor Yellow
        Invoke-Checked $Python -m hm_recommender.sample_data --output data/raw
        Write-Host ""
    }

    Write-Host "Running EDA..." -ForegroundColor Cyan
    Invoke-Checked $Python -m hm_recommender.eda --config $Config
    Write-Host ""

    Write-Host "Evaluating popularity baseline..." -ForegroundColor Cyan
    Invoke-Checked $Python -m hm_recommender.baseline --config $Config
    Write-Host ""

    Write-Host "Training model. Progress is shown below..." -ForegroundColor Green
    Invoke-Checked $Python -m hm_recommender.train --config $Config
    Write-Host ""

    if ($Mode -eq "default") {
        Write-Host "Done. Metrics are in reports\full\, model is in models\full\best_model.pt" -ForegroundColor Green
    }
    else {
        Write-Host "Done. Metrics are in reports\smoke\, model is in models\smoke\best_model.pt" -ForegroundColor Green
    }
}
finally {
    Pop-Location
}
