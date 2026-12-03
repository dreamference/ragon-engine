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
| P4 recovery | the ballast released | within 10 s requests are admitted again, and L1 is back within its spread |

The memory pressure figure is reported as a number (`memory pressure 0` when the kernel saw none), peak and mean
over each step.

## Pass rule

Written down before each release's run, and the same for every release:

- every greedy output equal, token for token, to the previous release's output for the same request (L1-L4, P2,
  P3; in P2 the requests both releases finished, since the ballast refuses a different set each run); a change
  that moves an output says why, and `tests/validate` holds its new references;
- L1 and L2 throughput no lower than the previous release's median minus its spread;
- L4 time to first token within the bar of the release plan;
- P1-P4 as in the table, with no exception.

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

## Windows (win2-box)

    python bench\gate\gate.py --platform win2 --build DIR --previous RUNDIR --out RUNDIR

The profile `bench/gate/win2.json` serves the same model, drafter and sparse head from the box's own copies (each
model's `dir`, the revision its index's SHA-256), with the HIP build's runtime directories on `PATH` and without the
vision tower (the HIP build has none). What differs from Linux:

- The counters (`bench/agentlong/hostmem.py`, through PDH): "available" is the `Available MBytes` counter (free,
  zeroed and standby pages; a GPU allocation on the unified-memory box takes from it), next to the commit charge and
  the commit limit, and the GPU adapters' dedicated and shared usage. Windows has no pressure-stall figure: the
  memory pressure reported is the hard-fault rate, `Pages Input/sec` (pages read from disk to resolve faults); the
  summary names the figure it used (`pressure_figure`).
- The commit limit: every GPU allocation is charged to the commit as well as taken from the available memory, and an
  allocation past the commit limit fails even with pages available (the limit is the RAM plus the page file, 136.9 GB
  on the box's 128 GB). The guard (`bench/agentlong/mem_guard.py`) therefore applies its 8,192 MB floor to the smaller
  of the available memory and the commit headroom; there is no pressure rule.
- The ballast commits and locks its chunks (`VirtualAlloc` and `VirtualLock`, the working set raised to hold them),
  so they count against both figures the way a GPU allocation does.
- Freezes: the driver asks `/health` every second through each step and records the longest gap; a gap over 30 s, or
  a step the step watchdog had to stop (after twice its estimate, at least 10 min), fails the step (pass rule:
  `<step> no freeze`). The same holds on Linux.
