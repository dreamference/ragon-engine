# Measures what the packed load takes of shared GPU memory on this box, and says which rule that supports
# (dreamference/ragon-tracker#4477). It loads no model and changes no setting. Nothing else may use the GPU meanwhile.
#
#   advisor_shared_memory.ps1 -Build <dir> [-Load 83]
#
# The program refuses a rise of shared memory because on Windows a GPU block that does not fit goes there without an
# error, and then runs slowly. Four pinned upload windows of 64 MiB belong there; each may cost its own size and no more.
# What the GPU runtime takes for itself has a bound of its own, 8 MiB, which this measurement confirms or replaces.
# -Load also allocates one block of that many GiB, as a half does: only on a box with 96 GiB set aside for the GPU.
#
# The last line is `rule=X`. The table was written before any of these readings:
#   E  a start above 8 MiB, or three runs that differ by more than 1 MiB: no rule yet, find out why
#   B  a window costs more than 64 MiB after the start: its limit is its size and that rounding
#   C  a device block adds shared memory, a larger one more: the weights need one step of their own with a measured bound
#   D  another step of a load adds shared memory after the start: that use belongs into packed_start()
#   A  none of these: the rule as it is, with the largest start seen as its bound
# Exit code: 0 for A, 1 for another rule or a sequence that failed.
param([Parameter(Mandatory = $true)][string]$Build, [ValidateRange(0, 96)][int]$Load = 0)
$ErrorActionPreference = 'Stop'
$Probe = @('ragon-shared-memory-probe.exe', 'ragon-shared-memory-probe') | ForEach-Object { Join-Path $Build $_ } |
  Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1
if (-not $Probe) { throw "no ragon-shared-memory-probe in $Build" }
$MiB = 1MB
$Failed = $false
# The lines of one sequence, each with its step, shared bytes and their change.
function Read-Sequence([string[]]$Arguments) {
  Write-Host "== $Arguments"
  $global:LASTEXITCODE = $null
  $ErrorActionPreference = 'Continue'
  $Lines = @(& $Probe @Arguments 2>&1 | ForEach-Object { "$_" })
  $Code = $global:LASTEXITCODE
  $Lines | ForEach-Object { Write-Host $_ }
  if ($Code -isnot [int] -or $Code -ne 0 -or $Lines[-1] -ne 'end') {
    Write-Host "the sequence did not end: exit $Code"
    $script:Failed = $true
  }
  foreach ($Line in $Lines) {
    if ($Line -match '^(.+?)\s+shared=(\d+) change=(-?\d+) ') {
      [pscustomobject]@{ Step = $Matches[1]; Shared = [long]$Matches[2]; Change = [long]$Matches[3] }
    }
  }
}
$Starts = @()
$Sized = @()
foreach ($Run in 1..3) {
  foreach ($What in 'bare', 'windows', 'steps') { $null = Read-Sequence @($What) }
  $Starts += , @(Read-Sequence @('start'))
  $Sized += , @(Read-Sequence @('device'))
}
if ($Load) { $Sized += , @(Read-Sequence @('load', "$Load")) }
$Runs = $Starts + $Sized
if ($Failed) { 'rule=none'; exit 1 }
$Rule = 'A'
$Largest = 0
# From the weakest finding to the one that decides first.
foreach ($Sequence in $Runs) {
  $Seen = $false
  foreach ($Line in $Sequence) {
    if ($Line.Step -eq 'packed_start') {
      $Seen = $true
      $Largest = [Math]::Max($Largest, $Line.Change)
    } elseif ($Seen -and $Line.Step -notmatch '^(window \d|freed)' -and $Line.Change -gt 0) {
      Write-Host "after the start: $($Line.Step) adds $($Line.Change) bytes"
      $Rule = 'D'
    }
  }
  if (-not $Seen) { Write-Host 'a sequence without its start'; $Failed = $true }
}
$One = @($Starts[0] | Where-Object { $_.Step -eq '1 GiB on the device' } | ForEach-Object { $_.Change })
foreach ($Sequence in $Sized) {
  $Blocks = @($Sequence | Where-Object { $_.Step -match '^\d+ GiB on the device$' })
  if ($Blocks.Count -eq 0 -or $One.Count -ne 1) { $Failed = $true; continue }
  if (@($Blocks | Where-Object { $_.Change -gt 0 -and $_.Change -gt $One[0] }).Count) { $Rule = 'C' }
}
foreach ($Sequence in $Runs) {
  foreach ($Line in $Sequence) {
    if ($Line.Step -match '^window \d$' -and $Line.Change -gt 64 * $MiB) {
      Write-Host "$($Line.Step) costs $($Line.Change - 64 * $MiB) bytes above its size"
      $Rule = 'B'
    }
  }
}
foreach ($Group in $Starts, @($Sized[0..2])) {
  foreach ($i in 0..($Group[0].Count - 1)) {
    $Same = @($Group | ForEach-Object { $_[$i].Shared } | Sort-Object)
    if ($Same.Count -ne 3 -or $Same[2] - $Same[0] -gt $MiB) {
      Write-Host "$($Group[0][$i].Step): three runs read $($Same -join ', ') bytes"
      $Rule = 'E'
    }
  }
}
if ($Largest -gt 8 * $MiB) { $Rule = 'E' }
if ($Failed) { $Rule = 'none' }
"largest start: $Largest bytes"
"rule=$Rule"
exit [int]($Rule -ne 'A')
