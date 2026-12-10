# The serving benchmark and the memory-pressure gate

CONTRIBUTING.md, rule 5: a release passes both on every platform it ships, and a change to scheduling, memory or
cache gives their numbers in its description. A user feels a regression here first (a slower answer with others
waiting, a refused request, a machine that swaps), and the unit tests never see it, so it is a gate rather than a
benchmark read now and then.

## Load

Each load runs three times; the median is the number and max minus min the spread. Greedy decoding throughout, so
every output is also compared with the previous release's output for the same request.

| load | what | measured |
| --- | --- | --- |
| L1 one stream | the sixteen agentlong turns (`bench/agentlong/n_streams.py --streams 1`; 28.5K to 57.3K prompt tokens) | time to first token, decode tokens/s |
| L2 several streams | the same turns at 4, 8 and 16 streams at once (`--streams 4`, `8`, `16`), cold and `--warm` | per-stream decode tokens/s, aggregate tokens/s, time to first token p50 and max |
| L3 cold start | from `ragon-serve` started to the first token of the first turn | seconds |
| L4 return after idle | a 100K-token conversation, idle for an hour (the KV cache left to the server's own eviction), then the next turn | time to first token |

## Memory pressure

The box runs nothing else during the gate. A ballast process (anonymous memory, touched page by page) makes the
pressure; the gate records MemAvailable and the kernel's memory pressure (`/proc/pressure/memory`, `full avg10`)
every 0.5 s, and `bench/agentlong/mem_guard.sh` watches the server throughout.

| step | how | what must hold |
| --- | --- | --- |
| P1 refused at start | a session count or context the host cannot hold (`bench/agentlong/admission_check.sh`) | `ragon-serve` exits 3 with the reason before it touches the GPU |
| P2 held below the reserve | while L2 at 8 streams runs, the ballast takes MemAvailable below the server's admission reserve | new requests get HTTP 503 `host_memory_low` with Retry-After; running requests finish with output equal to the unloaded run; `/health` answers; the guard never fires; MemAvailable never below 8,192 MB |
| P3 cache short | L2 at 16 streams with the KV pool sized for 8 | the cache evicts least recently used first; an evicted conversation prefills again with output equal to the unloaded run; no request fails |
| P4 recovery | the ballast released | within 10 s requests are admitted again, and L1 decode is at or above the L1 bar: the L1 median minus the larger of the L1 spread and 2 % of the median (`P4_FLOOR_SHARE` in `bench/gate/passrule.py`) |

Every server the gate starts finds the host as one that runs nothing else: before each start the gate's ballast
pushes the page cache out (the server sizes its prefix KV store from free memory, which counts no page cache), and the
store each server got is recorded from its `prefix KV store:` log line. An L1 or P2+P4 whose server got less store
than it asked for is a setup fault, not a measurement: the gate runs it once more and keeps the first attempt beside
it (`rep<N>/<step>-short-store`); a second short store ends the run as SETUP FAULT (exit 4), neither pass nor fail.
L1 is three runs, each on a fresh server; the summary prints their median, spread, the 2 % floor and the bar used
for P4, and the old bar (median minus spread) beside it for 0.9.10.

The memory pressure figure is reported as a number (`memory pressure 0` when the kernel saw none), peak and mean
over each step.

## Pass rule

Written down before each release's run, and the same for every release:

- every greedy output equal, token for token, to the previous release's output for the same request (L1-L4, P2,
  P3; in P2 the requests both releases finished, since the ballast refuses a different set each run); a change
  that moves an output says why, and `tests/validate` holds its new references;
- L1 and L2 throughput no lower than the previous release's median minus its spread, with no request refused or
  failed in L1, L2 or P4 (a speed row measures only the requests that ran);
- L4 time to first token within the bar of the release plan;
- P1-P4 as in the table, with no exception;
- during P2-P4 no freeze (two memory samples, taken every 0.5 s, never more than 30 s apart) and the server not
  killed (by the guard or by the kernel).

A failure blocks the release; the gate is not re-run until it passes.

## Boxes

One box per platform, the platform's validate box ([validate.md](validate.md)); on the GB10 box the gate runs
inside a daytime GPU window, never beside another job.

## The record

Each run writes one JSON file per load and step, and a summary that names, for every number (rule 7): the box, the
build (commit), the model files (repository and revision), the prompts (the agentlong manifest's SHA-256), the
repetitions, the one command that re-runs it, and whether the outputs agreed with the reference.

## Running it

    bench/gate/gate.sh --platform gb10 --build DIR --previous RUNDIR --out RUNDIR [--deadline HH:MM]

The driver (`bench/gate/gate.py`) starts ragon-serve with the platform profile's flags (`bench/gate/gb10.json`:
production's flags, the model, drafter and sparse-head revisions, and the P-step settings), runs the loads and steps
above three times with the idle hour of L4 once per repetition and the other loads in between (about 2 h 15 min a
repetition on the GB10 box), and writes `RUNDIR/rep<N>/<step>.json`, `samples.jsonl` (MemAvailable and memory
pressure every 0.5 s) and `summary.json`; it exits 1 when the pass rule fails. Without `--previous` the run is the
baseline the next release is compared with. `bench/gate/passrule.py SUMMARY --previous SUMMARY` re-evaluates a
recorded run. The settings the GB10 profile uses:

- P2: `--admit-reserve-mb 12288` and a ballast target of 10,240 MB (the reserve minus 2 GB). With the default
  reserve of 8,192 MB, the reserve minus 2 GB would cross the 8,192 MB floor, which the ballast never does.
- P3: `--sessions 8 --max-context 65536`, L2 at 16 streams `--warm`; eight sessions of 196,608 tokens do not fit.
- L4: no bar yet; the time to first token is reported.

The ballast (`bench/gate/ballast.py`) locks and writes anonymous memory until MemAvailable reaches its target, gives
memory back within 1,024 MB of the floor, and frees everything when signalled or when the driver exits.

## The Mac (Metal)

`bench/gate/gate.sh --platform mac --build DIR --models DIR --out RUNDIR` with the profile `bench/gate/mac.json`: the
128 GB recipe the Mac node starts (`--max-context 262144 --chunk 2048` and no `--sessions`: the tier's four sessions, fewer when
macOS reports less than they need with the 24,576 MB request reserve kept free, four on an idle M5 Max; the drafter and its sparse
head), the model directories under `--models` by their `local` names (the Mac boxes keep no Hugging Face cache).
Unified memory has no MemAvailable and no PSI; `bench/gate/hostmem.py` and ragon-serve's reader use one definition:

- available memory: the kernel's own figure, `kern.memorystatus_level` (the percent jetsam counts as available) of
  `hw.memsize`: 127,139 MB (97 %) on an idle 128 GiB M2 Ultra. vm_stat's free + file-backed + purgeable pages, the
  first definition, is sampled beside it but not used: under the ballast its free pages saw-tooth by ~12 GB about once
  a second (median 18.5 GB, minimum 5.4 GB while the level held 18-19 % = 24 GB), so no floor can be read from it;
- pressure: the kernel's level (`kern.memorystatus_vm_pressure_level`: 1 normal, 2 warning, 4 critical, where
  jetsam kills); beside it the compressor's occupancy, swap in use and swap-outs, reported per step.

The floor and the stop rule are the GB10's, read the macOS way, and fixed before the first Mac run:
`bench/agentlong/mem_guard.sh` kills the server when available memory is below 8,192 MB, when the level is critical
for 5 s, or when swap in use grows by more than 2,048 MB. On macOS P2 judges the engine's own swap instead (owner
ruling 12-08): after P4 the gate runs a ballast-only control, the P2 server idle with no streams, the same ballast
after the same 60 s, held as long as P2 held it. P2 passes its swap check when its swap growth is at most the
control's + 2,048 MB; its guard keeps the 8,192 MB floor and the critical-level rule but has no swap rule, and so
does the control's. The control runs after P2, so P2 starts from a clean swap baseline and whatever P2 left in swap
can only shrink the control. On studio-1 (macOS 27.2) the ballast beside an idle server swapped +8,075 MB within
3 min, while P2 with 8 streams swapped +2.5-2.9 GB. Every other P2 check is unchanged. The Metal server locks its buffers and in-place weights
(mlock): unlocked, macOS hands the slot pages a conversation has not reached yet to other processes. The ballast locks its pages (on macOS a locked page is
wired, as Metal's buffers are while the GPU runs) and fills them with a random pattern, which the compressor cannot
shrink. P1's cases are a host reserve no machine has and 16 sessions of 262,144 tokens (16 x 16.2 GiB). P2 refuses
below 24,576 MB (ragon-serve's Metal default) with a ballast target of 22,528 MB, not the GB10's 12,288 and 10,240:
macOS defends ~15 % of memory by swapping, and with the server's ~95 GB locked on 128 GB a ballast aiming at 10 GB
swapped 58,888 pages and stalled at 19.7 GB, while at 22-23.6 GB it swapped 404 pages in 300 s. P3 keeps the GB10's 8
sessions and 16 warm streams but serves at `--max-context 131072`: t14's prompt is 65,451 tokens, so at
65,536 it stopped after 85 tokens with finish `length` where the unloaded run wrote 613, on both Studios. 8 slots at
131,072 hold about as much as the default 4 at 262,144. A run leaves steps out with `--steps` (for instance the pressure steps and the loads they
compare with: `--steps L1,L2-8-cold,L2-16-warm,P1,P2+P4,P3`); the pass rule reports a step left out as not run.
The Metal server keeps no prefix KV store and prints no store line, so on the Mac the room before a server start is
only the gate's ballast gone (no page cache squeeze), every server's store reads "none", and no Mac run is a store
setup fault. P4 takes the same bar: on the Mac validate box's three reps (L1 median 39.08 tok/s, spread 0.02) the 2 % floor
sets it at 38.298.
