# est_minutes=5 needs=gpu platform=windows
# Work package #4914 on a Windows AMD box, one step a command: by itself `tests`; `shared` takes about 10 minutes,
# `plan` 1 and `half` up to 45. The caller holds the box's lane; nothing here changes a setting.
#
#   4914.ps1 -Step tests  -Build <dir>                      the memory readings (#3326), the certificate (#347), the rules (#4477)
#   4914.ps1 -Step shared -Build <dir> [-Load 83]           what the runtime takes of shared memory (#4477); -Load on a 96 GiB box.
#                                                           Its PASS says nothing about dedicated memory (#203, #546): that is `plan`
#   4914.ps1 -Step plan   -Build <dir> -Stage 0|1 -Pin <sha256> -Work <dir>
#                                                           this box's own yes or no before a load (#203, #546)
#   4914.ps1 -Step half   ... -Half <dir> -Reference <dir> -ReferencePin <sha256> -Judge <kit>\judge.py
#                                                           the half's load and layers (#206); <Work>\peer.json is the other box's plan
#
# `half` passes only if the program and the kit's judge both say so. For the judge it leaves one record per block in <Work>,
# own-<n>.json: what the log and the journal were before and after, and both receipts. The judge compares no file of either box
# with the kit's seal here, and says so; the kit's own run-half.sh does. A block that was killed leaves no record: use a new <Work>.
# <Build> (or RAGON_BUILD) is what scripts\build_windows_hip.ps1 made of this checkout. `plan` writes its receipt to <Work>\receipt.json. Run
# `half` only after `shared` ended with rule=A on both boxes: before that the bound of the start is not measured.
param(
  [ValidateSet('tests', 'shared', 'plan', 'half')][string]$Step = 'tests',
  [string]$Build = $env:RAGON_BUILD,
  [ValidateRange(0, 96)][int]$Load = 0,
  [ValidateSet(0, 1)][int]$Stage = 0,
  [string]$Pin,
  [string]$Work,
  [string]$Half,
  [string]$Reference,
  [string]$ReferencePin,
  [string]$Judge
)
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$Scripts = Join-Path $Root 'scripts'
$Head = if ($env:RUN_HEAD) { $env:RUN_HEAD } else { 'unknown' }
if (-not $env:RUN_HEAD -and (Get-Command git -CommandType Application -ErrorAction SilentlyContinue)) {
  $ErrorActionPreference = 'Continue'
  $Said = & git -C $Root rev-parse HEAD 2>$null
  if ($LASTEXITCODE -eq 0) { $Head = "$Said" }
  $ErrorActionPreference = 'Stop'
}
# The programs load vcpkg's and the GPU runtime's libraries from here.
$env:PATH = "$Build;$env:VCPKG_ROOT\installed\x64-windows\bin;$env:HIP_PATH\bin;$env:PATH"
function Get-Size([string]$Path) { if (Test-Path -LiteralPath $Path -PathType Leaf) { (Get-Item -LiteralPath $Path).Length } else { 0 } }
function Get-Sum([string]$Path) {
  if (Test-Path -LiteralPath $Path -PathType Leaf) { (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant() }
}
$Needs = @{ tests = 'gpu'; shared = 'gpu'; plan = 'gpu'; half = 'model' }[$Step]
$Code = 1
try {
  # A script that ends without an exit code of its own did not run to its end.
  $global:LASTEXITCODE = $null
  if (-not $Build -or -not (Test-Path -LiteralPath $Build -PathType Container)) {
    Write-Host 'no build: name it with -Build or RAGON_BUILD'
  } elseif ($Step -eq 'tests') {
    $CTest = (Get-Command ctest -CommandType Application | Select-Object -First 1).Source
    $Names = @('advisor_packed_load', 'link_certificate', 'own_memory', 'windows_memory')
    $Code = 0
    foreach ($Name in $Names) {
      & $CTest --test-dir $Build --no-tests=error --output-on-failure -R "^$Name$" | Tee-Object -Variable Said | Out-Host
      if ($LASTEXITCODE -ne 0 -or "$Said" -match 'Skipped') { $Code = 1 }
    }
  } elseif ($Step -eq 'shared') {
    & (Join-Path $Scripts 'advisor_shared_memory.ps1') -Build $Build -Load $Load | Out-Host
    $Code = $global:LASTEXITCODE
    Write-Host 'this step says nothing about dedicated memory: it is no proof for #203 or #546'
  } elseif (-not $Pin -or -not $Work) {
    Write-Host "-Step $Step needs -Pin and -Work"
  } elseif ($Step -eq 'plan') {
    $Said = @(& (Join-Path $Scripts 'advisor_packed_half.ps1') -Stage $Stage -Build $Build -Pin $Pin -Work $Work -Inventory)
    $Code = $global:LASTEXITCODE
    $Said | Out-Host
    # Without the byte order mark that Windows PowerShell would write, which the program does not read.
    if ($Code -eq 0) { [IO.File]::WriteAllText((Join-Path (Resolve-Path $Work).ProviderPath 'receipt.json'), "$($Said[-1])") }
  } elseif (-not $Judge -or -not (Test-Path -LiteralPath $Judge -PathType Leaf)) {
    Write-Host 'the half needs its judge: -Judge <kit>\judge.py'
  } else {
    $Work = (Resolve-Path -LiteralPath $Work).ProviderPath
    $Log = Join-Path $Work 'half.log'
    $Journal = Join-Path $Work 'journal/progress.txt'
    # Read before the load: without either receipt the judge could not pass it.
    $Record = [ordered]@{ run = "half-$Stage"; block = @(Get-ChildItem -LiteralPath $Work -Filter 'own-*.json').Count + 1; role = 'own'
      stage = $Stage; ran = $true; code = $null; began = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds(); ended = $null
      receipt = [IO.File]::ReadAllText((Join-Path $Work 'receipt.json')).Trim(); peer = [IO.File]::ReadAllText((Join-Path $Work 'peer.json')).Trim()
      log_before = Get-Size $Log; log_after = $null; log_sha = $null; journal_before = Get-Sum $Journal; journal_after = $null }
    & (Join-Path $Scripts 'advisor_packed_half.ps1') -Stage $Stage -Build $Build -Pin $Pin -Work $Work -Half $Half `
      -Reference $Reference -ReferencePin $ReferencePin | Out-Host
    $Code = $global:LASTEXITCODE
    $Record.code = "$Code"
    $Record.ended = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds()
    $Record.log_after = Get-Size $Log
    $Record.log_sha = Get-Sum $Log
    $Record.journal_after = Get-Sum $Journal
    [IO.File]::WriteAllText((Join-Path $Work "own-$($Record.block).json"), ($Record | ConvertTo-Json -Compress))
    if ($Code -eq 0) {
      Write-Host "judge: $(Get-Sum $Judge)"
      $global:LASTEXITCODE = $null
      & (Get-Command python -CommandType Application | Select-Object -First 1).Source -I $Judge "$Stage" $Record.run $Work one-box | Out-Host
      $Code = $global:LASTEXITCODE
    }
    if ($Code -eq 75) { Write-Host 'the time ended between two layers: the same command with a fresh peer.json goes on' }
  }
} catch {
  Write-Host "$_"
  $Code = 1
}
$Result = if ($Code -is [int] -and $Code -eq 0) { 'PASS' } else { 'FAIL' }
"step=$Step"
"RUN-RESULT issue=4914 result=$Result platform=windows head=$Head needs=$Needs"
exit [int]($Result -ne 'PASS')
