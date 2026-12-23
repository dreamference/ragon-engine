# Checks one half of the packed advisor alone on this box (docs/advisor-packed-windows.md).
#
#   advisor_packed_half.ps1 -Stage 0|1 -Build <dir> -Pin <sha256> -Work <dir> -Inventory
#   advisor_packed_half.ps1 -Stage 0|1 -Build <dir> -Pin <sha256> -Work <dir> -Half <dir> -Reference <dir>
#     -ReferencePin <sha256> [-Minutes 45]
#
# -Inventory prints this box's memory receipt for the other box. Without it the script needs the other box's receipt
# in <Work>\peer.json, not older than an hour. It exits 0 when every check passed, 1 on a miss, and 75 when -Minutes
# ran out between two layers: the same command with a fresh receipt continues there.
param(
  [Parameter(Mandatory = $true)][ValidateSet(0, 1)][int]$Stage,
  [Parameter(Mandatory = $true)][string]$Build,
  [Parameter(Mandatory = $true)][string]$Pin,
  [Parameter(Mandatory = $true)][string]$Work,
  [switch]$Inventory,
  [string]$Half,
  [string]$Reference,
  [string]$ReferencePin,
  [int]$Minutes = 45
)
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
New-Item -ItemType Directory -Force $Work | Out-Null
$Config = Join-Path $Work 'packed-check.toml'
[IO.File]::WriteAllText($Config, "[features]`nadvisor_windows_pair = true`n")
$env:PATH = "$Build;$env:VCPKG_ROOT\installed\x64-windows\bin;$env:HIP_PATH\bin;$env:PATH"
$Launch = @((Join-Path $Root 'scripts/advisor_pair_launch.py'), '--config', $Config, '--cuts', '24',
  '--engine', (Join-Path $Build 'ragon-advisor-packed.exe'), '--stage', "$Stage", '--manifest-sha256', $Pin)
if ($Inventory) {
  & python @Launch --packed-check inventory
  exit $LASTEXITCODE
}
if ((Get-FileHash (Join-Path $Half 'manifest.json') -Algorithm SHA256).Hash.ToLowerInvariant() -ne $Pin) {
  throw 'unexpected pack'
}
$Load = @('--ckpt', $Half, '--peer-preflight', (Join-Path $Work 'peer.json'))
$Log = Join-Path $Work 'half.log'
# Native stderr must not end the script: the exit code alone decides.
$ErrorActionPreference = 'Continue'
if (-not (Test-Path (Join-Path $Work 'progress.txt'))) {
  & python @Launch @Load --packed-check projection 2>&1 | ForEach-Object { "$_" } | Tee-Object $Log -Append
  if ($LASTEXITCODE) { exit 1 }
}
& python @Launch @Load --packed-check half --reference $Reference --reference-sha256 $ReferencePin --work $Work `
  --minutes $Minutes 2>&1 | ForEach-Object { "$_" } | Tee-Object $Log -Append
exit $LASTEXITCODE
