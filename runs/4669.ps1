# est_minutes=3
# runs\4669.ps1 -Build DIR [-Head COMMIT]: ragon-pair-tests.exe ends with exit 0 on Windows, first the case of an answer's
# record alone, then the whole program. DIR is a finished build of this commit (scripts\build_windows_hip.ps1); the folder of
# OpenSSL's DLLs must be on PATH. -Head names the commit where the source is no git checkout. No GPU is used.
param([string]$Build = 'build', [string]$Head = '')
$exe = Join-Path $Build 'ragon-pair-tests.exe'
if (-not (Test-Path $exe)) { Write-Output "no $exe"; exit 1 }
if (-not $Head) { $Head = & git -C (Split-Path -Parent $PSScriptRoot) rev-parse HEAD; if ($LASTEXITCODE -ne 0) { exit 1 } }
$result = 'PASS'
foreach ($case in @('answer-line'), @()) {
  & $exe @case
  $code = $LASTEXITCODE
  Write-Output ('ragon-pair-tests {0}: exit {1} (0x{1:X8})' -f "$case", $code)
  if ($code -ne 0) { $result = 'FAIL' }
}
Write-Output "RUN-RESULT issue=4669 result=$result platform=Windows head=$Head needs=none"
if ($result -ne 'PASS') { exit 1 }
