<#
.SYNOPSIS
Launch AeroTriage Odisha against the isolated prepared demonstration database.

.DESCRIPTION
Starts Streamlit using environment overrides (`AEROTRIAGE_DB_PATH`,
`AEROTRIAGE_UPLOADS_DIR`, `AEROTRIAGE_FRAMES_DIR`) pointing to `data\demo\` so
the default `data\aerotriage.db` and `data\uploads\` remain completely untouched.
Never prints `.env` or API secret values, and never silently seeds or resets data.
#>
[CmdletBinding()]
param(
    [int]$Port = 8501,
    [switch]$ResetFromBackup,
    [switch]$Headless
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$PythonExe = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$AppPy = Join-Path $RepoRoot "app.py"
$DemoDir = Join-Path $RepoRoot "data\demo"
$DemoDb = Join-Path $DemoDir "aerotriage_demo.db"
$BackupDb = Join-Path $DemoDir "aerotriage_demo_backup.db"
$DemoUploads = Join-Path $DemoDir "uploads"
$DemoFrames = Join-Path $DemoUploads "extracted_frames"
$SynthFixture = Join-Path $DemoDir "fixtures\synthetic_unusable_blurred.png"

if (-not (Test-Path $PythonExe)) {
    Write-Error "Virtual environment python not found at '$PythonExe'. Run 'uv sync --dev' first."
    exit 1
}

if (-not (Test-Path $AppPy)) {
    Write-Error "Streamlit entry point not found at '$AppPy'."
    exit 1
}

if ($ResetFromBackup) {
    if (-not (Test-Path $BackupDb)) {
        Write-Error "Backup demo database not found at '$BackupDb'."
        exit 1
    }
    Copy-Item -Path $BackupDb -Destination $DemoDb -Force
    Write-Host "[ResetFromBackup] Restored '$DemoDb' from '$BackupDb'." -ForegroundColor Yellow
}

if (-not (Test-Path $DemoDb)) {
    Write-Error "Prepared demo database not found at '$DemoDb'. Run with -ResetFromBackup if '$BackupDb' exists."
    exit 1
}

New-Item -ItemType Directory -Path $DemoUploads -Force | Out-Null
New-Item -ItemType Directory -Path $DemoFrames -Force | Out-Null

$env:AEROTRIAGE_DB_PATH = $DemoDb
$env:AEROTRIAGE_UPLOADS_DIR = $DemoUploads
$env:AEROTRIAGE_FRAMES_DIR = $DemoFrames

Write-Host "=== AeroTriage Odisha — Isolated Demo Launcher ===" -ForegroundColor Cyan
Write-Host "Repo Root      : $RepoRoot"
Write-Host "Demo Database  : $DemoDb (default data\aerotriage.db untouched)"
Write-Host "Demo Uploads   : $DemoUploads"
if (Test-Path $SynthFixture) {
    Write-Host "Blur Fixture   : $SynthFixture"
}
if (Test-Path (Join-Path $RepoRoot ".env")) {
    Write-Host ".env Status    : Present locally (credentials kept private)"
} else {
    Write-Host ".env Status    : Not present (offline-safe / fallback mode)"
}
Write-Host "Starting Streamlit on http://localhost:$Port ..." -ForegroundColor Green

$StreamlitArgs = @(
    "-m", "streamlit", "run", $AppPy,
    "--server.port", "$Port",
    "--browser.gatherUsageStats", "false"
)
if ($Headless) {
    $StreamlitArgs += @("--server.headless", "true")
}

Push-Location $RepoRoot
try {
    & $PythonExe @StreamlitArgs
} finally {
    Pop-Location
}
