# Runs every fixture of the packed advisor on this box (docs/advisor-packed-windows.md). Exits 0 only when all of them ran
# and passed.
#
#   advisor_packed_fixtures.ps1 -Build <dir>
param([Parameter(Mandatory = $true)][string]$Build)
$Root = Split-Path -Parent $PSScriptRoot
foreach ($Test in @('advisor_packed_ops', 'advisor_packed_gpu', 'advisor_packed_load', 'ragon-packed-half-tests',
    'ragon-packed-half-gpu-tests', 'advisor_pair_switch')) {
  & ctest --test-dir $Build --no-tests=error --output-on-failure -R "^$Test$"
  if ($LASTEXITCODE) {
    "missing or failing fixture $Test"
    exit 1
  }
}
# Only the long fixtures leave groups out and replay that. ctest shows a run without numpy as skipped; here it fails.
foreach ($Test in @('ragon-packed-half-tests', 'ragon-packed-half-gpu-tests')) {
  & python (Join-Path $Root 'tests/tools/packed_half.py') (Join-Path $Build "$Test.exe") --long
  if ($LASTEXITCODE) {
    "the long fixture of $Test did not pass: exit $LASTEXITCODE"
    exit 1
  }
}
'every fixture passed'
exit 0
