# Runs every fixture of the packed advisor on this box (docs/advisor-packed-windows.md). Exits 0 only when all of them ran
# and passed.
#
#   advisor_packed_fixtures.ps1 -Build <dir>
param([Parameter(Mandatory = $true)][string]$Build)
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
# A missing program ends the script here.
$CTest = (Get-Command ctest -CommandType Application | Select-Object -First 1).Source
$Python = (Get-Command python -CommandType Application | Select-Object -First 1).Source
# The exit code of one program, or a text when it did not start: then no code of its own exists.
function Invoke-Fixture([string]$Program, [string[]]$Arguments) {
  $global:LASTEXITCODE = $null
  try { & $Program @Arguments | Out-Host } catch { return "not started: $_" }
  if ($null -eq $global:LASTEXITCODE) { return 'not started' }
  $global:LASTEXITCODE
}
foreach ($Test in @('advisor_packed_ops', 'advisor_packed_gpu', 'advisor_packed_load', 'ragon-packed-half-tests',
    'ragon-packed-half-gpu-tests', 'ragon-packed-chain-tests', 'ragon-packed-chain-gpu-tests', 'advisor_pair_switch')) {
  $Code = Invoke-Fixture $CTest @('--test-dir', $Build, '--no-tests=error', '--output-on-failure', '-R', "^$Test$")
  if ($Code -isnot [int] -or $Code -ne 0) {
    "missing or failing fixture ${Test}: $Code"
    exit 1
  }
}
# Only the long fixtures leave groups out and replay that. ctest shows a run without numpy as skipped; here it fails.
foreach ($Test in @('ragon-packed-half-tests', 'ragon-packed-half-gpu-tests')) {
  $Code = Invoke-Fixture $Python @((Join-Path $Root 'tests/tools/packed_half.py'), (Join-Path $Build "$Test.exe"), '--long')
  if ($Code -isnot [int] -or $Code -ne 0) {
    "the long fixture of $Test did not pass: exit $Code"
    exit 1
  }
}
'every fixture passed'
exit 0
