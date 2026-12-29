# Measures what the packed load takes of shared GPU memory on this box, and says which rule that supports
# (dreamference/ragon-tracker#4477). It loads no model and changes no setting. Nothing else may use the GPU meanwhile.
#
#   advisor_shared_memory.ps1 -Build <dir> [-Load 83]
#
# The program refuses a rise of shared memory because on Windows a GPU block that does not fit goes there without an
# error, and then runs slowly. Four pinned upload windows of 64 MiB belong there; each may cost its own size and no more.
# What the GPU runtime takes for itself has a bound of its own, 13 MiB, which this measurement confirms or replaces.
# Each `start` and `load` must show `window 1` to `window 4` once each, in that order, between packed_start and the device
# block. A window that is missing, twice, elsewhere or unreadable was not measured, and then no rule is named. In every
# sequence each reading is the one before plus its change; where it is not, a line was lost, and no rule is named either.
# `counts` repeats each operation 4096 times on two blocks of 4 KiB. A load has room for its start and its windows only, so
# those blocks may cost one window, 64 MiB. The blocks and the first fill together may add 1 MiB more, once: that is this
# program's own setup, not a load's. No later repetition may add a byte. An operation without its reading names no rule.
# -Load also allocates one block of that many GiB, as a half does: only on a box with 96 GiB set aside for the GPU.
#
# The last line is `rule=X`. The table was written before any of these readings, except the 1 MiB for the small blocks: it
# was added after two Windows boxes took 983,040 bytes there once a sequence, in every run, and nothing in any load:
#   E  a start above 13 MiB, or three runs that differ by more than 1 MiB: no rule yet, find out why
#   B  a window costs more than 64 MiB after the start: its limit is its size and that rounding
#   C  a device block adds shared memory, a larger one more: the weights need one step of their own with a measured bound
#   D  another step of a load, or a repeated operation beyond that 1 MiB, adds shared memory after the start: that use
#      belongs into packed_start()
#   A  none of these: the rule as it is, with the largest start seen as its bound
# Exit code: 0 for A, 1 for another rule, a sequence that failed, or a window or repeated operation that was not measured.
# This judges shared memory alone. Whether the box has enough dedicated memory is asked by advisor_packed_half.ps1 -Inventory.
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
  $Before = [long]0
  foreach ($Line in $Lines) {
    if ($Line -match '^(.+?)\s+shared=(\d+) change=(-?\d+) ') {
      $Name, $Now, $Rise = $Matches[1], ($Matches[2] -as [long]), ($Matches[3] -as [long])
      if ($null -ne $Now -and $null -ne $Rise) {
        if ($Before + $Rise -ne $Now) {
          Write-Host "a reading is missing before ${Name}: $Before bytes and a change of $Rise are not $Now"
          $script:Failed = $true
        }
        $Before = $Now
        [pscustomobject]@{ Step = $Name; Shared = $Now; Change = $Rise }
        continue
      }
    }
    if ($Line -match '^(window|fill|copy|kernel)\b') {
      [pscustomobject]@{ Step = "unreadable: $Line"; Shared = [long]0; Change = [long]0 }
    }
  }
}
# One reading of each window, in order, right after the start: anything else leaves a window unmeasured.
function Test-Windows($Sequence, [string]$Name) {
  $Steps = @($Sequence | ForEach-Object { $_.Step })
  $At = [array]::IndexOf($Steps, 'packed_start')
  $Four = if ($At -ge 0) { @($Steps | Select-Object -Skip ($At + 1) -First 4) -join ', ' }
  $All = @($Steps | Where-Object { $_ -match '^(unreadable: )?window\b' })
  if ($Four -cne 'window 1, window 2, window 3, window 4' -or $All.Count -ne 4) {
    Write-Host "${Name}: not one reading each of window 1 to window 4 after packed_start, but: $($All -join ', ')"
    $script:Failed = $true
  }
}
# The two small blocks, then each repeated operation to its end: anything else leaves an operation unmeasured.
$Blocks4K = '4 KiB pinned, 4 KiB on the device'
function Test-Counts($Sequence, [string]$Name) {
  $All = @($Sequence | ForEach-Object { $_.Step } |
      Where-Object { $_ -ceq $Blocks4K -or $_ -match ' 4096 times$|^unreadable: ' })
  $Due = @($Blocks4K) + @('fill', 'copy from pinned', 'kernel', 'copy to plain' | ForEach-Object { "$_ 4096 times" })
  if (($All -join '; ') -cne ($Due -join '; ')) {
    Write-Host "${Name}: not one reading of each repeated operation, but: $($All -join '; ')"
    $script:Failed = $true
  }
}
$Starts = @()
$Sized = @()
$Counts = @()
foreach ($Run in 1..3) {
  foreach ($What in 'bare', 'windows', 'steps') { $null = Read-Sequence @($What) }
  $Counts += , @(Read-Sequence @('counts'))
  Test-Counts $Counts[-1] "counts, run $Run"
  $Starts += , @(Read-Sequence @('start'))
  Test-Windows $Starts[-1] "start, run $Run"
  $Sized += , @(Read-Sequence @('device'))
}
if ($Load) {
  $Sized += , @(Read-Sequence @('load', "$Load"))
  Test-Windows $Sized[-1] "load $Load"
}
$Runs = $Starts + $Sized
if ($Failed) { 'rule=none'; exit 1 }
$Rule = 'A'
$Largest = 0
# From the weakest finding to the one that decides first.
foreach ($Sequence in $Runs + $Counts) {
  $Seen = $false
  $First = 0
  foreach ($Line in $Sequence) {
    if ($Line.Step -eq 'packed_start') {
      $Seen = $true
      $Largest = [Math]::Max($Largest, $Line.Change)
    } elseif ($Seen -and $Line.Step -notmatch '^(window \d|freed)') {
      if ($Line.Step -ceq $Blocks4K) {
        $First += [Math]::Max(0, $Line.Change - 64 * $MiB)
      } elseif ($Line.Step -ceq 'fill 1') {
        $First += [Math]::Max(0, $Line.Change)
      } elseif ($Line.Change -gt 0) {
        Write-Host "after the start: $($Line.Step) adds $($Line.Change) bytes"
        $Rule = 'D'
      }
    }
  }
  if ($First -gt 0) { Write-Host "first use of the small blocks: $First bytes above one window" }
  if ($First -gt $MiB) { $Rule = 'D' }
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
if ($Largest -gt 13 * $MiB) { $Rule = 'E' }
if ($Failed) { $Rule = 'none' }
"largest start: $Largest bytes"
'this says nothing about dedicated memory: it is no proof for #203 or #546'
"rule=$Rule"
exit [int]($Rule -ne 'A')
