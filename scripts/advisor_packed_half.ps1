# Checks one half of the packed advisor alone on this box (docs/advisor-packed-windows.md).
#
#   advisor_packed_half.ps1 -Stage 0|1 -Build <dir> -Pin <sha256> -Work <dir> -Inventory
#   advisor_packed_half.ps1 -Stage 0|1 -Build <dir> -Pin <sha256> -Work <dir> -Half <dir> -Reference <dir>
#     -ReferencePin <sha256> [-Minutes 45]
#
# -Inventory prints this box's memory receipt for the other box. Without it the script needs the other box's receipt
# in <Work>\peer.json, not older than an hour. It exits 0 when every check passed and half.log holds all of it, 1 on a
# miss or when the check did not start, and 75 when -Minutes ran out between two layers: the same command with a fresh
# receipt continues there and first repeats the results of the finished layers.
param(
  [Parameter(Mandatory = $true)][ValidateSet(0, 1)][int]$Stage,
  [Parameter(Mandatory = $true)][string]$Build,
  [Parameter(Mandatory = $true)][string]$Pin,
  [Parameter(Mandatory = $true)][string]$Work,
  [switch]$Inventory,
  [string]$Half,
  [string]$Reference,
  [string]$ReferencePin,
  [ValidateRange(1, 45)][int]$Minutes = 45
)
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$Work = (New-Item -ItemType Directory -Force $Work).FullName
$Config = Join-Path $Work 'packed-check.toml'
$Switch = "[features]`nadvisor_windows_pair = true`n"
# A file of that name with other text is somebody else's: it is left as it is, and nothing starts.
if (-not (Test-Path -LiteralPath $Config)) {
  $File = [IO.File]::Open($Config, 'CreateNew')
  try { $File.Write([Text.Encoding]::ASCII.GetBytes($Switch), 0, $Switch.Length) } finally { $File.Dispose() }
}
if ([IO.File]::ReadAllText($Config) -cne $Switch) { throw "$Config is not a file of this check" }
$env:PATH = "$Build;$env:VCPKG_ROOT\installed\x64-windows\bin;$env:HIP_PATH\bin;$env:PATH"
$Launch = @((Join-Path $Root 'scripts/advisor_pair_launch.py'), '--config', $Config, '--cuts', '24',
  '--engine', (Join-Path $Build 'ragon-advisor-packed.exe'), '--stage', "$Stage", '--manifest-sha256', $Pin)
# A missing program ends the script here. One that does not start leaves no exit code, and that is no pass.
$Python = (Get-Command python -CommandType Application | Select-Object -First 1).Source
$global:LASTEXITCODE = $null
if ($Inventory) {
  & $Python @Launch --packed-check inventory
  if ($null -eq $global:LASTEXITCODE) { exit 1 }
  exit $global:LASTEXITCODE
}
if ((Get-FileHash (Join-Path $Half 'manifest.json') -Algorithm SHA256).Hash.ToLowerInvariant() -ne $Pin) {
  throw 'unexpected pack'
}
# The log is only ever added to. A run whose log is not complete is no evidence, whatever its checks say. An unwritable log stops it before the load.
$Log = [IO.StreamWriter]::new((Join-Path $Work 'half.log'), $true)
$Log.AutoFlush = $true
$Lost = ''
function Keep([string]$Line) {
  $Line
  try { $Log.WriteLine($Line) } catch { $script:Lost = "$_" }
}
Keep "start=$([DateTime]::UtcNow.ToString('s'))Z stage=$Stage"
# Native stderr must not end the script: the exit code alone decides.
$ErrorActionPreference = 'Continue'
try {
  & $Python @Launch --ckpt $Half --peer-preflight (Join-Path $Work 'peer.json') --packed-check half `
    --reference $Reference --reference-sha256 $ReferencePin --work $Work --minutes $Minutes 2>&1 |
    ForEach-Object { Keep "$_" }
} catch { Keep "$_" }
$Code = $global:LASTEXITCODE
if ($null -eq $Code) {
  Keep 'the check did not start'
  $Code = 1
}
Keep "exit=$Code"
try { $Log.Dispose() } catch { $Lost = "$_" }
if ($Lost) {
  "half.log is not complete: $Lost"
  exit 1
}
exit $Code
