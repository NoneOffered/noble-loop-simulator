# Interactive Hamilton login (password + MFA). Version 3.
# Avoids `ssh -O check` before connect — Windows OpenSSH stderr breaks PowerShell.

$Host.UI.RawUI.WindowTitle = "Noble Loop - Hamilton login v3"
$hostAlias = "hamilton"
$mux = Join-Path $env:USERPROFILE ".ssh\sockets\hamilton-mux"
$config = Join-Path $env:USERPROFILE ".ssh\config"
$sockets = Join-Path $env:USERPROFILE ".ssh\sockets"

Clear-Host
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  Noble Loop -> Hamilton login  (v3)" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

if (-not (Test-Path $config)) {
    Write-Host "ERROR: Missing $config" -ForegroundColor Red
    Read-Host "Press Enter to close"
    exit 1
}

New-Item -ItemType Directory -Force -Path $sockets | Out-Null

function Test-MuxAlive {
    if (-not (Test-Path $mux)) { return $false }
    # Use cmd so stderr cannot become a PowerShell terminating error.
    cmd /c "ssh -O check $hostAlias 1>nul 2>nul"
    return ($LASTEXITCODE -eq 0)
}

if (Test-MuxAlive) {
    Write-Host "SSH master already up - testing hop..." -ForegroundColor Green
    cmd /c "ssh $hostAlias \"echo OK from %%COMPUTERNAME%%\""
    # Remote echo is better:
    ssh $hostAlias "echo OK from `$(hostname) as `$(whoami)"
    Write-Host ""
    Read-Host "Press Enter to close"
    exit 0
}

Write-Host "No live master - authenticating now." -ForegroundColor Yellow
Write-Host "When prompted:"
Write-Host "  - Type yes if asked to trust the host fingerprint"
Write-Host "  - Enter your Durham CIS password (typing is hidden)"
Write-Host "  - Complete MFA (app / code)"
Write-Host ""

# Interactive auth — must stay in this console.
ssh -fN $hostAlias
$code = $LASTEXITCODE
Write-Host ""

if ($code -ne 0) {
    Write-Host "Login FAILED (exit $code)." -ForegroundColor Red
    Write-Host "Wrong password, MFA timeout, or no Hamilton account yet."
    Read-Host "Press Enter to close"
    exit $code
}

Start-Sleep -Seconds 1
if (-not (Test-MuxAlive)) {
    Write-Host "Login command finished but mux is not alive." -ForegroundColor Red
    Write-Host "Windows OpenSSH mux can be unreliable. Fallback:"
    Write-Host "  Leave an interactive session open all day:"
    Write-Host "    ssh hamilton"
    Write-Host ""
    Write-Host "Trying interactive login now so you can verify account access..."
    ssh $hostAlias
    Read-Host "Press Enter to close"
    exit 1
}

Write-Host "SUCCESS - master is up (v3)." -ForegroundColor Green
ssh $hostAlias "echo Connected to `$(hostname) as `$(whoami)"
Write-Host ""
Write-Host "You can close this window."
Read-Host "Press Enter to close"
