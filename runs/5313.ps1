# est_minutes=1
# runs\5313.ps1 -Build DIR [-Head COMMIT] [-Pair FILE]: the packed kernels read 16 weights at once and give the values of one
# at a time (ragon-packed-gpu-tests, on the GPU). -Pair is stage 0's .jsonl of a start of both PCs with the real weights
# (scripts\advisor_packed_pair.ps1): every answer of it must have needed less than 2 seconds a token. Before this change it
# was 7.7. DIR is a finished build of this commit; the GPU runtime's DLLs must be on PATH.
param([string]$Build = 'build', [string]$Head = '', [string]$Pair = '')
$exe = Join-Path $Build 'ragon-packed-gpu-tests.exe'
if (-not (Test-Path $exe)) { Write-Output "no $exe"; exit 1 }
if (-not $Head) { $Head = & git -C (Split-Path -Parent $PSScriptRoot) rev-parse HEAD; if ($LASTEXITCODE -ne 0) { exit 1 } }
$lines = & $exe
$ok = $LASTEXITCODE -eq 0 -and $lines -contains 'whole rows: pass'
$lines
if ($Pair) {
  $answers = @(Get-Content $Pair -ErrorAction Stop | ForEach-Object { $_ | ConvertFrom-Json } | Where-Object { $_.decode_ms })
  if (-not $answers) { Write-Output "no answer in $Pair"; $ok = $false }
  foreach ($a in $answers) {
    $each = $a.decode_ms / $a.ids.Count
    Write-Output ('{0}: {1:n0} ms a token, prefill {2:n0} ms' -f $a.id, $each, $a.prefill_ms)
    if ($each -ge 2000) { $ok = $false }
  }
}
$result = if ($ok) { 'PASS' } else { 'FAIL' }
$needs = if ($Pair) { 'two-nodes' } else { 'gpu' }
Write-Output "RUN-RESULT issue=5313 result=$result platform=Windows head=$Head needs=$needs"
if (-not $ok) { exit 1 }
