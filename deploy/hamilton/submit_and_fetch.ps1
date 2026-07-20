# Sync repo → Hamilton, submit a Slurm job, wait, pull results back.
# Requires a live ControlMaster: .\deploy\hamilton\connect.ps1
#
# Usage:
#   .\deploy\hamilton\submit_and_fetch.ps1
#   .\deploy\hamilton\submit_and_fetch.ps1 -Script deploy/hamilton/smoke.sbatch -Cores 1 -Mem 4G -Time 0:20:0
#   .\deploy\hamilton\submit_and_fetch.ps1 -RemoteRoot /nobackup/abcd12/noble-loop-simulator

param(
    [string]$RemoteRoot = "",
    [string]$Script = "deploy/hamilton/smoke.sbatch",
    [int]$Cores = 0,
    [string]$Mem = "",
    [string]$Time = "",
    [int]$PollSeconds = 30,
    [switch]$SkipSync,
    [switch]$NoWait
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $RepoRoot

# Ensure master is up
& (Join-Path $PSScriptRoot "connect.ps1") -CheckOnly
if ($LASTEXITCODE -ne 0) {
    Write-Host "Opening SSH master first..."
    & (Join-Path $PSScriptRoot "connect.ps1")
}

if (-not $RemoteRoot) {
    $who = (ssh hamilton "echo `$USER").Trim()
    if (-not $who) { Write-Error "Could not resolve remote username via ssh hamilton" }
    $RemoteRoot = "/nobackup/$who/noble-loop-simulator"
    Write-Host "RemoteRoot default: $RemoteRoot"
}

# Ensure remote directory exists
ssh hamilton "mkdir -p '$RemoteRoot'"

if (-not $SkipSync) {
    Write-Host "Syncing repo → hamilton:$RemoteRoot ..."
    # Prefer rsync if available (Git Bash / WSL); else scp of key trees.
    $rsync = Get-Command rsync -ErrorAction SilentlyContinue
    if ($rsync) {
        rsync -az --delete `
            --exclude '.git' `
            --exclude 'frontend/node_modules' `
            --exclude 'node_modules' `
            --exclude '.pytest_cache' `
            --exclude '__pycache__' `
            --exclude 'results' `
            --exclude '_restore_backup' `
            --exclude '_tmp_recover' `
            "$RepoRoot/" "hamilton:$RemoteRoot/"
    }
    else {
        Write-Host "rsync not found — using scp of source trees (install Git rsync or WSL for faster sync)."
        ssh hamilton "mkdir -p '$RemoteRoot/src' '$RemoteRoot/deploy' '$RemoteRoot/examples' '$RemoteRoot/config' '$RemoteRoot/ui' '$RemoteRoot/projects'"
        scp -r `
            (Join-Path $RepoRoot "src") `
            (Join-Path $RepoRoot "deploy") `
            (Join-Path $RepoRoot "examples") `
            (Join-Path $RepoRoot "config") `
            (Join-Path $RepoRoot "ui") `
            (Join-Path $RepoRoot "projects") `
            (Join-Path $RepoRoot "pyproject.toml") `
            (Join-Path $RepoRoot "README.md") `
            "hamilton:$RemoteRoot/"
    }
}

$sbatchArgs = @()
if ($Cores -gt 0) { $sbatchArgs += @("-c", "$Cores") }
if ($Mem) { $sbatchArgs += @("--mem=$Mem") }
if ($Time) { $sbatchArgs += @("-t", $Time) }

$sbatchCmd = "cd '$RemoteRoot' && sbatch $($sbatchArgs -join ' ') '$Script'"
Write-Host "Submitting: $sbatchCmd"
$submitOut = ssh hamilton $sbatchCmd
Write-Host $submitOut
if ($submitOut -notmatch "Submitted batch job (\d+)") {
    Write-Error "Could not parse Slurm job id from: $submitOut"
}
$jobId = $Matches[1]
Write-Host "Job ID: $jobId"

if ($NoWait) {
    Write-Host "Not waiting. Later: ssh hamilton 'squeue -j $jobId'"
    exit 0
}

Write-Host "Waiting for job $jobId (poll every ${PollSeconds}s)..."
while ($true) {
    $state = (ssh hamilton "sacct -j $jobId -n -X -o State --parsable2 | head -1").Trim()
    if (-not $state) {
        $sq = (ssh hamilton "squeue -j $jobId -h -o %T").Trim()
        if (-not $sq) { $state = "UNKNOWN" } else { $state = $sq }
    }
    Write-Host ("[{0}] {1}" -f (Get-Date -Format "HH:mm:ss"), $state)
    if ($state -match "COMPLETED|FAILED|CANCELLED|TIMEOUT|NODE_FAIL|OUT_OF_MEMORY|BOOT_FAIL|DEADLINE") {
        break
    }
    if ($state -match "PENDING|RUNNING|CONFIGURING|COMPLETING|UNKNOWN") {
        Start-Sleep -Seconds $PollSeconds
        continue
    }
    # Treat empty after vanish from squeue as done; sacct should catch it next loop
    Start-Sleep -Seconds $PollSeconds
}

Write-Host "Fetching results and Slurm logs..."
New-Item -ItemType Directory -Force -Path (Join-Path $RepoRoot "results") | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $RepoRoot "results\hamilton_logs") | Out-Null

scp "hamilton:$RemoteRoot/slurm-*$jobId.*" (Join-Path $RepoRoot "results\hamilton_logs\") 2>$null
ssh hamilton "test -d '$RemoteRoot/results' && echo HAS_RESULTS || echo NO_RESULTS" | ForEach-Object {
    if ($_ -match "HAS_RESULTS") {
        if (Get-Command rsync -ErrorAction SilentlyContinue) {
            rsync -az "hamilton:$RemoteRoot/results/" (Join-Path $RepoRoot "results\")
        }
        else {
            scp -r "hamilton:$RemoteRoot/results/*" (Join-Path $RepoRoot "results\")
        }
    }
}

Write-Host "Done. Logs in results\hamilton_logs\ ; sim outputs under results\ if produced."
