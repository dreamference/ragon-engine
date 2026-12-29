# est_minutes=1
# runs\4621.ps1 -Build DIR [-Head COMMIT]: ragon-advisor-packed.exe ends by itself when the adapter cannot be read, with a
# stderr that is full and that nobody reads. DIR is a finished build of this commit (scripts\build_windows_hip.ps1); the
# folders of OpenSSL's and the GPU runtime's DLLs must be on PATH. -Head names the commit where the source is no git
# checkout. The runtime is shown no GPU, so none is used. The pair's own program and the memory guard: runs/4621.sh.
param([string]$Build = 'build', [string]$Head = '', [string]$Python = 'python')
$root = Split-Path -Parent $PSScriptRoot
$exe = Join-Path $Build 'ragon-advisor-packed.exe'
if (-not (Test-Path $exe)) { Write-Output "no $exe"; exit 1 }
if (-not $Head) { $Head = & git -C $root rev-parse HEAD; if ($LASTEXITCODE -ne 0) { exit 1 } }
& $Python (Join-Path $root 'tests\tools\packed_full_stderr.py') (Resolve-Path $exe).Path
$result = if ($LASTEXITCODE -eq 0) { 'PASS' } else { 'FAIL' }
Write-Output "RUN-RESULT issue=4621 result=$result platform=Windows head=$Head needs=none"
if ($result -ne 'PASS') { exit 1 }
