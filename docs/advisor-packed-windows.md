# The packed advisor pair on Windows

The first sections check one half alone; [the pair](#the-pair-in-service) follows. Run them after the Windows GPU window opens for this release. Use the same reviewed engine build, v2 pack manifest and reference digest on the designated pair. Keep the product feature off outside this run. The cut is 24, with one 65,536-token session per half.

## Prepare the references on a CPU build host

Use Python 3.11+ with NumPy and the fetched front half. Supply the manifest file SHA-256 from the approved pack record. This differs from the ModelStore download identity. The reference generator verifies the manifest and assigned file hashes, then runs every layer of the half through the independent CPU model. Keep the printed reference SHA-256 with the evidence. Each output directory must be new or empty. Transfer the resulting reference directory to the front box.

```sh
python3 tests/glm53/packed_reference.py "$FRONT_HALF" "$REFERENCE/front" --stage 0 \
  --manifest-sha256 "$MANIFEST_SHA256" --tokens tokens.txt
python3 tests/glm53/packed_reference.py "$BACK_HALF" "$REFERENCE/back" --stage 1 \
  --manifest-sha256 "$MANIFEST_SHA256" --tokens tokens.txt --input "$REFERENCE/front/layer_23.bf16"
```

`tokens.txt` holds one comma-separated list of 2,060 to 4,096 token IDs. The indexer first leaves a group out at token 2,052. The last eight tokens are also replayed one at a time, and these replays must leave groups out too. The box check refuses a shorter prompt before it loads the half.

## Inventory on both boxes

In an authorized Windows lane slot, open PowerShell in the engine checkout. Use a fresh build directory. The standard HIP build needs the configured TheRock, vcpkg and XGrammar paths. The advisor targets also need the OpenSSL 3 and nlohmann-json development packages in the build prefix. Set the following variables per box. `$Stage` is 0 on the front and 1 on the back. `$Evidence` is a directory shared for this run or copied between the boxes.

```powershell
$Stage = 0
$Build = Join-Path $PWD 'build-packed-205'
$Half = Read-Host 'Fetched half directory'
$Pin = Read-Host 'Approved manifest file SHA-256'
$Evidence = Read-Host 'Evidence directory'
New-Item -ItemType Directory -Force $Evidence | Out-Null
& ./scripts/build_windows_hip.ps1 -Source $PWD -Build $Build
if ($LASTEXITCODE) { throw 'HIP build failed' }
$env:PATH = "$Build;$env:VCPKG_ROOT\installed\x64-windows\bin;$env:HIP_PATH\bin;$env:PATH"
foreach ($Exe in @('ragon-advisor-packed','ragon-packed-gpu-tests','ragon-packed-half-gpu-tests','ragon-packed-chain-gpu-tests')) {
    if (-not (Test-Path (Join-Path $Build "$Exe.exe"))) { throw "Missing HIP target $Exe" }
}
& ./scripts/advisor_packed_fixtures.ps1 -Build $Build
if ($LASTEXITCODE) { throw 'Missing or failing fixture' }
if ((Get-FileHash (Join-Path $Half 'manifest.json') -Algorithm SHA256).Hash.ToLowerInvariant() -ne $Pin) { throw 'Unexpected pack' }
& ./scripts/advisor_packed_half.ps1 -Stage $Stage -Build $Build -Pin $Pin -Work $Evidence -Inventory |
    Out-File -NoClobber -Encoding ascii (Join-Path $Evidence "inventory-$Stage-$((Get-Date).ToString('yyyyMMdd-HHmmss')).json")
if ($LASTEXITCODE) { throw "Stage $Stage inventory refused" }
```

The fixture script needs Python 3.11+ with NumPy. It also runs the two long fixtures, the only ones that leave groups out and replay that. Plain `ctest` reports a long fixture without NumPy as skipped, and a skip is not a pass here.

Read both receipts before loading either half. Set the dedicated GPU memory of each box to 96 GiB. Each must report at least 98,048 MiB dedicated: a box with that setting may read up to 256 MiB less than 98,304. Compare the two different `machine` digests. The inventory hashes the Windows installation identity locally and refuses an unreadable identity. Inventory records memory and the supplied manifest digest; keep the separate file hash check above. The engine takes measured adapter occupancy off the dedicated memory, preserves 12 GiB of it, which holds the desktop's share, a further 64 MiB driver margin, and 10 GiB each of available host memory and commit. Record the OS-visible RAM and page-file configuration alongside the receipts. Required available system and process commit is the reported planned peak rounded up to MiB plus 10,240 MiB. The host must also hold the four pinned windows and the check's own rows, about 0.6 GiB for a front half and 2,100 tokens. The check counts those rows before it allocates anything. Record the page file on **each** box.

The front half wants a box with nothing else on the GPU. On a box that reports 98,128 MiB it is refused once other programs hold more than 93 MiB, and at 98,048 MiB once they hold more than 13. The back half has 538 MiB more room. So give stage 0 to the box that reports more and runs no other GPU program. The refusal says how much other programs hold.

A box set to 96 GiB leaves Windows about 32 GiB, so its page file must be larger than the size Windows manages by itself. That size does not grow in time for the load. The refusal names the size to enter for this box. Open System, Advanced system settings, Performance, Settings, Advanced, Virtual memory, Change. Turn off the automatic size, choose Custom size and enter that number as both the initial and the maximum size. Then repeat the inventory.

```powershell
$Now = (Get-Date).ToString('yyyyMMdd-HHmmss')
Get-CimInstance Win32_OperatingSystem | Select-Object TotalVisibleMemorySize,FreePhysicalMemory |
    Out-File -NoClobber (Join-Path $Evidence "ram-$Stage-$Now.txt")
Get-CimInstance Win32_PageFileUsage | Select-Object AllocatedBaseSize,CurrentUsage,PeakUsage |
    Out-File -NoClobber (Join-Path $Evidence "pagefile-$Stage-$Now.txt")
```

## One half alone

Copy the other stage's newest receipt to `$Evidence\peer.json`. A later run may replace that copy, because each block records the receipt it used in the journal. Run within one hour of the receipts, with the other box idle. A receipt from this installation is refused even when its stage is correct. The same receipt may be reused on the designated pair through 3,600 seconds after inventory. Repeat the inventory if either reading expires.

```powershell
$Reference = Read-Host 'Reference directory of this half'
$ReferencePin = Read-Host 'Reference SHA-256 from the CPU run'
& ./scripts/advisor_packed_half.ps1 -Stage $Stage -Build $Build -Pin $Pin -Work $Evidence -Half $Half `
    -Reference $Reference -ReferencePin $ReferencePin -Minutes 45
```

Exit code 0 means every check passed and 1 means a miss. 75 means the time limit ended the run between two layers. The same command with a fresh receipt then continues at the next layer. `half.log` keeps every line of all runs. A run that could not write all of it exits 1, and so does one that did not start. `-Minutes` takes 1 to 45, so that a load, the layers and one layer of overrun fit in a 60-minute hold of the box.

`$Evidence\journal` records the finished layers of one check with every line they printed: this executable, stage, pack and reference. A layer counts only after its block passed the memory check, and a block is recorded only together with its memory reading: the receipt, the adapter's use at the start and its peak, the least memory left, the shared usage before the load, after the GPU runtime has started and after each of the four pinned windows. Each later run first repeats the recorded lines, so the part of `half.log` from the last `start=` to `exit=0` is the whole evidence, even when an earlier log was lost. A record that misses a line, a part of a line or a part of a reading is refused. A layer that runs again after a killed block must leave the same rows, and a miss printed by the killed block still fails the check. Another build, pack or reference needs a new evidence directory. So does a run that failed its memory check. The check creates each rows file under a name of its own, refuses a name that is taken or whose creation its record does not show, and never removes or overwrites a file, because its content does not prove who wrote it. So the rows of every layer stay, about 69 MB per layer for 2,100 tokens. The script likewise only adds to `half.log`, and refuses a `packed-check.toml` with other text.

The load record gives the planned terms, maximum sampled adapter-wide dedicated usage and minimum sampled host, system and process commit headroom. The forced-spill trace on a 65,360 MiB dedicated carve-out recorded 21,461 to 30,389 MiB in the engine process's PDH shared counter. The DXGI LOCAL budget there was 113,383 MiB. The expectation that DXGI NON_LOCAL stays zero on this adapter is an inference. No NON_LOCAL measurement is available. One 64 MiB window pinned as the process's first allocation read 73,388,032 bytes on one box and 73,383,936 on the other. On the first box a 1 GiB device fill after it added 1,363,968, and freeing both gave nothing back. Later readings on the second box, with 96 GiB set aside, separate the two: the runtime's own share is 12,832,768 bytes, its last 983,040 come only with the third fill, and each of the four windows then costs exactly 64 MiB. A block of 83 GiB adds nothing.

`scripts/advisor_shared_memory.ps1 -Build $Build` takes that measurement on a box with nothing else on the GPU, without a model and in about ten minutes. It reads the shared memory after the start, after each window, after each device step and after blocks of 1, 4 and 8 GiB, three times. `-Load 83` adds one block as large as a half. Its last line names the rule that the readings support, by the table at the top of the script. Only `rule=A` confirms the 13 MiB bound. A run without one readable line for each of the four windows, in order after the start, names no rule. The measurement says nothing about dedicated memory; the inventory does.

The `memory` line of each block holds the `shared_bytes_before_pin` reading, `shared_bytes_after_start` and the four `shared_bytes_after_pin` readings. Later runs repeat it. The loader sums what the graphics kernel counts for its own process in the adapter's shared segments; every account may read that, a service's too. A segment that cannot be read refuses admission. Before the first window the loader makes four rounds of small uses of each kind of allocation, copy, fill and kernel, so that the GPU runtime takes its own shared memory then: at most 13 MiB, or the load is refused. Each 64 MiB pin after that may raise the reading by at most its own size. After the last pin, any rise above the measured baseline refuses the load, starting with the first device allocation. A missing reading is a reason to stop the run and record the refusal.

The first run also checks two packed impulse inputs through one projection. Then each layer runs twice, in chunks of 32 tokens, with one full 65,536-token session resident:

- `forced`: on the reference's own input rows.
- `free`: on the rows the previous layer left. At the last layer this is the half's boundary.

Both runs check the router by itself. The check repeats it on the host from the pack file and the exact BF16 rows the router received. Router and check follow the model's reference: the gate cast to F32, then the logits, the sigmoid and the bias in F64. A logit may be off by the bound of an F64 sum and a score by 2^-50 of itself, which is what two F64 calculations can differ by. All eight experts must be the best eight of the derived scores plus the pack's bias, with a tie to the lower expert. No tie is excused, however close. `router_scores_wrong` and `router_picks_wrong` must be 0. `router_least_margin` is the closest cutoff of the layer. Only two sums that agree to about 15 digits could fall differently on two machines, and that would be a miss with a margin near 1e-16. The ordinary router (`src/core/glm53/moe.cu`) does each step in F32, so its choice can differ where the cutoff is within an F32 rounding.

Both runs are also held against the reference's own choices. `picks_differ` counts the tokens with other experts. The reference keeps the row its router received. On the same row the router must pick the same experts, and from every other row of the reference the check must derive the reference's picks. `picks_against_reference` counts the tokens that fail this and must be 0. So a different expert can only come from a different row, by rounding before the router or, in the free run, by what the layers before it left. It is counted, and each row must meet the token bounds below (`router_input_l2`). The rows of a dense layer's query projection must meet them too (`projection_l2`).

In both runs each query must attend exactly the best groups of the indexer's own scores and the tokens of the unfinished group. `groups_wrong` counts the queries with another number of tokens or other groups and must be 0. `group_scores_invalid` counts the queries with a score that is not finite and must be 0 as well; the number of tokens is judged also then. Both runs count the queries that differ from the reference (`groups_differ`). In the forced run, on the reference's own rows, the number of tokens must be the same. A sparse group may differ for at most 1 % of the tokens, and only where the reference scored the exchanged groups alike, within 1e-4 of the last chosen one. `groups_with_clear_margin` counts the others and must be 0.

In both runs the last eight tokens are repeated one at a time from the saved state, after everything the prompt chunk appended for them was cleared. They must leave the same bits as the prompt chunk and choose the same experts and groups. Each token of a forced layer, of the boundary, and of a router's or query projection's row in either run must have cosine similarity at least 0.9999 and relative L2 error at most 0.015. The back half then checks the stream mean with its norm, the logits and the pick of the last eight tokens, from the reference's rows and from its own. Both must meet the same bounds. One pick of the eight may differ, and only where the reference puts the two tokens closer than twice the allowed logit error. `near_ties` counts it.

If only the boundary or a row of the free run misses while every forced layer passes, the model may be amplifying a difference no kernel made. Repeat the reference command with `--nudge` and without `--input`: it starts from the input the first run recorded and refuses any file changed since. It records how far the reference itself moves when each input value moves by one BF16 step: its boundary, and each layer's router input or query projection. Each token of the boundary is then judged on its own. A token inside both bounds passes, and its placebo is not asked. A token outside them passes only when it is off by at most twice its own placebo, and `excused` counts it. `over` counts every other token and fails the run. The same rule holds for each token of a router's or projection's row in the free run, against the placebo of that same row. Without a placebo a token outside the bounds fails. A placebo that is not finite is refused before anything loads, also when no token needs it. This excuses the boundary and these rows, not the head.

## The pair in service

The same program serves. Each box holds its half until the program's standard input closes, for one conversation at a time, with a 65,536-token context and prompt chunks of 32 tokens. The caller sets `RAGON_ADVISOR_WINDOWS_PAIR=1` from `[features] advisor_windows_pair`, or starts it through `scripts/advisor_pair_launch.py` with `--packed-check serve` or `drive`; without the switch it refuses before it reads anything.

```
ragon-advisor-packed --mode serve --stage 1 --stage-cuts 24 --manifest-sha256 PIN --ckpt HALF
  --listen HOST:PORT --link-key FILE --link-peers FILE
ragon-advisor-packed --mode drive --stage 0 --stage-cuts 24 --manifest-sha256 PIN --ckpt HALF
  --peer HOST:PORT --link-key FILE --link-peers FILE [--tokenizer FILE]
```

The memory rules are the checks': the box is refused before the load with exit code 75 and the reason on standard error, and a run that would cross a reserve fails its answer. No receipt of the other box is needed, because a stage that starts again meets a loaded one, which has no room to report. The link refuses a peer with another program, pack, chunk or context.

Standard output holds one JSON object a line. `{"state":"loading"}` comes once the box is admitted, `{"state":"loaded"}` after the load, `{"state":"listening","port":N}` from the back once it listens, and `{"state":"up"}` or `{"state":"down","why":...}` when a look at the link every 200 ms finds it changed. The front reads one job a line. An `id` is a string or an integer:

- `{"id":"a","messages":[...],"max_new":N}` for a chat, which needs `--tokenizer` with the model's `tokenizer.json`, or `{"id":"a","tokens":[...],"max_new":N}`.
- `{"id":"a","ids":[...],"digests":[...],"end":"stop"}` is its answer, with `text` for a chat: what follows the reasoning. `end` is `max_new` when the limit ended it.
- `{"id":"a","error":...,"why":...}` is an answer that failed. A line that is no such job gets one too, with a null `id` when it names none; so does a line of more than 64 bytes for each token of the context (4 MiB) and a prompt longer than the context. A lost back fails the running answer only; the front stays loaded, and its next job waits up to 30 seconds for the link.

Send `{"cancel":"a"}` on the same input to stop job `"a"`. During the prompt the front can start the next 32-token chunk while the back finishes the preceding one. The front checks for cancellation before each chunk. After it reads a cancel, at most four prompt chunk computations finish across the pair: one on the front and three on the back. During decoding the bound is one token step across the pair. Its one answer is `{"id":"a","error":"cancelled","why":"cancelled"}`. Every waiting job with that id gets the same answer without running. A string and an integer are distinct ids. A valid cancel has no reply of its own, including when its id is unknown or already finished. A malformed control gets a `bad_job` error with a null id.

The front runs one job at a time. Waiting jobs share a budget of 64 bytes per context token (4 MiB at 65,536 tokens). Queue entries, ids and retained line capacity count toward the limit. When the queue fills or the next job cannot fit, the reader pauses and the input pipe applies backpressure. A legal line too large to queue waits until it can run directly. A cancel behind a blocked job is read in input order as soon as space allows. While there is room, the reader can cancel the running job, including while it waits for the link. Closing input drains the jobs and writes one answer for each.

One command per box runs it by hand, stage 1 first. `$Address` is stage 1's address and port on both boxes. A preflight names everything that is missing at once and starts nothing then: a file, another pack, a port in use, a stage 1 that does not answer, or the box's own memory reading with its remedy. `-Check` stops after it.

```powershell
& ./scripts/advisor_packed_pair.ps1 -Stage 1 -Address $Address -Build $Build -Pin $Pin -Work $Evidence -Half $Half -Key $Key -Peers $Peers
& ./scripts/advisor_packed_pair.ps1 -Stage 0 -Address $Address -Build $Build -Pin $Pin -Work $Evidence -Half $Half -Key $Key -Peers $Peers `
    -Jobs jobs.jsonl -Tokenizer tokenizer.json
```

`tests/tools/packed_chain.py` runs the same stage, link and loop on small packs, on the CPU and on the GPU: the tokens and the digests of all logits equal the ones of both halves in one process, and a back that dies inside the prompt or a decode step costs one answer.
