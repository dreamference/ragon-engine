# Runs one stage of the packed pair on this box (docs/advisor-packed-windows.md). Start stage 1 first.
#
#   advisor_packed_pair.ps1 -Stage 1 -Address <this box>:<port> -Build <dir> -Pin <sha256> -Work <dir> -Half <dir>
#     -Key <file> -Peers <file> [-Check]
#   advisor_packed_pair.ps1 -Stage 0 -Address <stage 1's box>:<port> ... -Jobs <file> [-Tokenizer <file>] [-Check]
#
# A preflight first names everything that is missing, one `refused:` line each, and then nothing starts. -Check ends
# after it. Stage 1 serves until its standard input closes. Stage 0 answers the jobs of the file and exits 0 only when
# every job has an answer. The lines of each run stay in <Work>\pair-<stage>-<time>.jsonl, its messages beside them in .log.
param(
  [Parameter(Mandatory = $true)][ValidateSet(0, 1)][int]$Stage,
  [Parameter(Mandatory = $true)][string]$Address,
  [Parameter(Mandatory = $true)][string]$Build,
  [Parameter(Mandatory = $true)][string]$Pin,
  [Parameter(Mandatory = $true)][string]$Work,
  [Parameter(Mandatory = $true)][string]$Half,
  [Parameter(Mandatory = $true)][string]$Key,
  [Parameter(Mandatory = $true)][string]$Peers,
  [string]$Jobs,
  [string]$Tokenizer,
  [switch]$Check
)
$ErrorActionPreference = 'Stop'
$Why = @()
$Files = @{ 'the program' = Join-Path $Build 'ragon-advisor-packed.exe'; 'the link key' = $Key; 'the peer keys' = $Peers }
if ($Stage -eq 0) { $Files['the jobs'] = $Jobs }
if ($Tokenizer) { $Files['the tokenizer'] = $Tokenizer }
foreach ($Name in $Files.Keys) {
  if (-not $Files[$Name] -or -not (Test-Path -LiteralPath $Files[$Name] -PathType Leaf)) { $Why += "missing: $Name $($Files[$Name])" }
}
$Manifest = Join-Path $Half 'manifest.json'
if (-not (Test-Path -LiteralPath $Manifest)) { $Why += "missing: the half $Half" }
elseif ((Get-FileHash -LiteralPath $Manifest -Algorithm SHA256).Hash.ToLowerInvariant() -ne $Pin) { $Why += "$Half is not the pack $Pin" }
# Stage 1 must be able to listen there. Stage 0 needs a loaded stage 1, which listens only after its load.
$Socket = $null
try {
  $At = $Address.LastIndexOf(':')
  $Port = [int]$Address.Substring($At + 1)
  $Ip = [Net.Dns]::GetHostAddresses($Address.Substring(0, $At))[0]
  $Socket = [Net.Sockets.Socket]::new($Ip.AddressFamily, 'Stream', 'Tcp')
  if ($Stage -eq 1) { $Socket.Bind([Net.IPEndPoint]::new($Ip, $Port)) }
  else {
    # Windows PowerShell 5.1 finds no ConnectAsync here.
    $Wait = $Socket.BeginConnect($Ip, $Port, $null, $null)
    if (-not $Wait.AsyncWaitHandle.WaitOne(5000)) { throw 'no answer in 5 seconds' }
    $Socket.EndConnect($Wait)
  }
} catch {
  $What = if ($Stage -eq 1) { 'stage 1 cannot listen on' } else { 'stage 1 is not loaded, or a firewall is between, at' }
  $Why += "$What ${Address}: $($_.Exception.GetBaseException().Message)"
} finally { if ($Socket) { $Socket.Dispose() } }
# The program's own reading of this box. It also writes the switch file of $Work that the run below uses.
$Code = 'the reading did not start'
if (Test-Path -LiteralPath $Files['the program']) {
  $global:LASTEXITCODE = $null
  $ErrorActionPreference = 'Continue'
  try {
    $Said = & (Join-Path $PSScriptRoot 'advisor_packed_half.ps1') -Stage $Stage -Build $Build -Pin $Pin -Work $Work -Inventory 2>&1
    $Code = $global:LASTEXITCODE
  } catch { $Said = "$_" }
  $ErrorActionPreference = 'Stop'
  if ($Code -isnot [int] -or $Code -ne 0) { $Why += "this box: $Said" }
}
$Why | ForEach-Object { "refused: $_" }
if ($Why) { exit 1 }
"stage ${Stage}: the preflight passed"
if ($Check) { exit 0 }

$Work = (Resolve-Path -LiteralPath $Work).ProviderPath
$Run = Join-Path $Work "pair-$Stage-$([DateTime]::UtcNow.ToString('yyyyMMdd-HHmmss'))"
$Arguments = @((Join-Path $PSScriptRoot 'advisor_pair_launch.py'), '--config', (Join-Path $Work 'packed-check.toml'),
  '--cuts', '24', '--engine', $Files['the program'], '--stage', "$Stage", '--manifest-sha256', $Pin, '--ckpt', $Half,
  '--link-key', $Key, '--link-peers', $Peers)
if ($Stage -eq 1) { $Arguments += '--packed-check', 'serve', '--listen', $Address }
else { $Arguments += '--packed-check', 'drive', '--peer', $Address }
if ($Tokenizer) { $Arguments += '--tokenizer', $Tokenizer }
# The files hold the program's own bytes: a pipe of Windows PowerShell would change every letter outside ASCII.
$Start = @{ FilePath = (Get-Command python -CommandType Application | Select-Object -First 1).Source
  # Start-Process quotes nothing itself. In quotes, a backslash counts twice before a quote and at the end.
  ArgumentList = $Arguments | ForEach-Object { '"' + ($_ -replace '(\\*)"', '$1$1\"' -replace '(\\+)$', '$1$1') + '"' }
  RedirectStandardOutput = "$Run.jsonl"; RedirectStandardError = "$Run.log"; NoNewWindow = $true; Wait = $true; PassThru = $true }
if ($Stage -eq 0) { $Start['RedirectStandardInput'] = $Jobs }
"stage ${Stage}: $Run.jsonl"
$Code = (Start-Process @Start).ExitCode
Get-Content -LiteralPath "$Run.log" -Tail 5
if ($Stage -eq 0 -and $Code -eq 0) {
  $Answers = @(Get-Content -LiteralPath "$Run.jsonl" -Encoding UTF8 | ForEach-Object { $_ | ConvertFrom-Json } | Where-Object { $null -ne $_.ids })
  $Asked = @(Get-Content -LiteralPath $Jobs -Encoding UTF8 | Where-Object { $_.Trim() }).Count
  "$($Answers.Count) of $Asked jobs answered"
  if (-not $Asked -or $Answers.Count -ne $Asked) { $Code = 1 }
}
"exit=$Code"
exit $Code
