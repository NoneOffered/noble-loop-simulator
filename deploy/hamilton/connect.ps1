# Morning Hamilton connect: MFA/password at most once, then ControlMaster stays up.
# Usage:
#   .\deploy\hamilton\connect.ps1
#   .\deploy\hamilton\connect.ps1 -CheckOnly
#   .\deploy\hamilton\connect.ps1 -Force

param(
    [switch]$CheckOnly,
    [switch]$Force
)

$hostAlias = "hamilton"

function Test-HamiltonMaster {
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    $null = & ssh -O check $hostAlias 2>&1
    $ok = ($LASTEXITCODE -eq 0)
    $ErrorActionPreference = $prev
    return $ok
}

if (-not (Test-Path "$env:USERPROFILE\.ssh\config")) {
    Write-Error "Missing $env:USERPROFILE\.ssh\config — copy deploy\hamilton\ssh_config.snippet first."
}

New-Item -ItemType Directory -Force -Path "$env:USERPROFILE\.ssh\sockets" | Out-Null

if ($Force) {
    $ErrorActionPreference = "Continue"
    ssh -O exit $hostAlias 2>$null | Out-Null
}

if (Test-HamiltonMaster) {
    Write-Host "Hamilton SSH master is already up (no MFA needed)."
    exit 0
}

if ($CheckOnly) {
    Write-Host "Hamilton SSH master is DOWN. Run: .\deploy\hamilton\login.ps1"
    exit 1
}

Write-Host "Opening Hamilton SSH master (password/MFA if prompted)..."
$ErrorActionPreference = "Continue"
ssh -fN $hostAlias
if (-not (Test-HamiltonMaster)) {
    Write-Error "Failed to establish ControlMaster. Check VPN/account/ssh config User=."
}
Write-Host "Connected. Subsequent ssh/scp/rsync to 'hamilton' should not re-prompt today."
