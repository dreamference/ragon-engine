# est_minutes=1
# runs\5313.ps1 -Build DIR [-Head COMMIT] [-Pair FILE]: the packed kernels read 16 weights at once and give the values of one
# at a time (ragon-packed-gpu-tests, on the GPU). -Pair is stage 0's .jsonl of a start of both PCs with the real weights
# (scripts\advisor_packed_pair.ps1): every answer of it must have needed less than 2 seconds a token. Before this change it
# was 7.7. DIR is a finished build of this commit; the GPU runtime's DLLs must be on PATH.
param([string]$Build = 'build', [string]$Head = '', [string]$Pair = '')
$ErrorActionPreference = 'Stop'
$ok = $false
$commit = 'unknown'
try {
  $commit = if ($Head) { $Head } else { & git -C (Split-Path -Parent $PSScriptRoot) rev-parse HEAD }
  if (-not $commit) { $commit = 'unknown'; throw 'no commit: name it with -Head' }
  $lines = & (Join-Path $Build 'ragon-packed-gpu-tests.exe')
  $ok = $LASTEXITCODE -eq 0 -and $lines -contains 'whole rows: pass'
  $lines
  if ($Pair) {
    # Stage 0 also writes lines about its state and its peer; an answer, a failed one too, is a line with an id.
    $answers = @(Get-Content $Pair | Where-Object { $_.Trim() } | ForEach-Object { $_ | ConvertFrom-Json } |
        Where-Object { $_.PSObject.Properties['id'] })
    if (-not $answers) { Write-Output "no answer in $Pair"; $ok = $false }
    foreach ($a in $answers) {
      # Without tokens or without a time there is no time a token, and that is no fast answer.
      $tokens = @($a.ids | Where-Object { $null -ne $_ }).Count
      if (-not $tokens -or -not ($a.decode_ms -gt 0)) {
        Write-Output "$($a.id): $tokens tokens in $([double]$a.decode_ms) ms is no measured answer"
        $ok = $false
        continue
      }
      $each = $a.decode_ms / $tokens
      Write-Output ('{0}: {1:n0} ms a token, prefill {2:n0} ms' -f $a.id, $each, $a.prefill_ms)
      if ($each -ge 2000) { $ok = $false }
    }
  }
} catch {
  Write-Output "$_"
  $ok = $false
}
$result = if ($ok) { 'PASS' } else { 'FAIL' }
$needs = if ($Pair) { 'two-nodes' } else { 'gpu' }
Write-Output "RUN-RESULT issue=5313 result=$result platform=Windows head=$commit needs=$needs"
exit [int](-not $ok)
