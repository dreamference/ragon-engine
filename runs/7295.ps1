# est_minutes=6
# Pass a configured Windows build of this checkout with the compiler and runtime libraries on PATH.
param([string]$Build = 'build')
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path "$PSScriptRoot/..").Path
$head = git -C $root rev-parse HEAD
$result = 'FAIL'
try {
    $source = (Select-String '^CMAKE_HOME_DIRECTORY:INTERNAL=(.*)$' (Join-Path $Build 'CMakeCache.txt')).Matches.Groups[1].Value
    if ((Resolve-Path $source).Path -ne $root) { throw 'Build belongs to another checkout' }
    cmake -S $root -B $Build
    if ($LASTEXITCODE) { throw 'Configure failed' }
    cmake --build $Build --parallel 4 --target ragon-pair-tests
    if ($LASTEXITCODE) { throw 'Build failed' }
    ctest --test-dir $Build -j 8 --no-tests=error --output-on-failure -R '^advisor_pair_(coverage$|case_)'
    if ($LASTEXITCODE) { throw 'Pair tests failed' }
    $result = 'PASS'
} catch { Write-Output $_ }
Write-Output "RUN-RESULT issue=7295 result=$result platform=Windows head=$head needs=none"
if ($result -ne 'PASS') { exit 1 }
