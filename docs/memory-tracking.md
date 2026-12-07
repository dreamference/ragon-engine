# Memory-leak tracking

A server that leaks still passes every unit test and every one-hour benchmark. Users notice it after a day as a
slower machine, swap, or a refused request. This file gives the four tools that catch a leak before a release:

- counters on `/metrics`, read at any moment;
- a sanitizer build for the host code;
- a leak test that drives every request shape that creates and drops state;
- the soak rule a release must pass.

## What can leak

Everything the engine keeps falls into one of three groups. **Fixed at start** is allocated once and only freed at
exit. **Bounded** grows to a cap that an option or the model sets, and then stays there or evicts. **Per request**
must return to zero when its request ends, whether the request completes, fails or is aborted. A leak is a bounded
item that grows past its cap, or a per-request item that outlives its request.

### CUDA and HIP (one engine, `src/core/`, over `backend/<platform>/runtime.hpp`)

| what | group | where it is counted |
| --- | --- | --- |
| weights, the drafter, the LoRA slots | fixed at start | `mem_live_bytes{class="weights"}`, `{class="lora"}` |
| the step scratch, the session slots' KV and state | fixed at start | `{class="scratch"}`, `{class="sessions"}` |
| the session store (an evicted conversation's KV and state): buffers in use and kept spare for reuse | bounded (the store's budget) | `{class="store"}`, `engine_objects{kind="store_buffers"}`, `{kind="store_spare"}` |
| fork and rollback checkpoints, and their state slots (allocated on first use) | bounded (slots) | `{class="checkpoints"}`, `engine_objects{kind="checkpoints"}`, `{kind="checkpoint_slots"}` |
| the shared-prefix KV tree | bounded (its pages) | `engine_objects{kind="prefix_kv_nodes"}`, `{kind="prefix_kv_bytes"}` |
| the image-embedding cache (a stream-ordered pool, released at its threshold) | bounded | `{class="embed"}`, `engine_objects{kind="embed_entries"}` |
| the image decode buffers (nvJPEG) | per request | `{class="image"}` |
| step graphs per slot (keyed by slot, row range and top-K) and the draft graphs | bounded (the shapes in use) | `engine_objects{kind="graphs"}`, `session_objects{kind="graphs"}` |
| a slot's history, shadow records and mapped KV pages | bounded (the context) | `session_objects{slot=...}` |
| grammar constraints on a slot | per request | `engine_objects{kind="constraints"}` |
| compiled grammars | bounded (an LRU of 256 MiB) | `grammar_cache{kind="entries"}`, `{kind="bytes"}` |
| the split-K buffer of `stream_gemm` | bounded (the largest shape) | `{class="other"}` |
| streams, events, instantiated graphs | fixed or bounded | `gpu_handles{handle=...}` |
| request handlers and their exchanges (aborted streams included) | per request | `http_live_objects{kind=...}` |
| a thread per connection (mini_http), its event base kept in a pool | per request; the pool is bounded by the peak connections | `process_threads`, `process_open_handles` |

The allocation counters see every allocation that goes through the runtime's funnels (`gpu::device_alloc`,
`host_alloc`, `pool_alloc_async` and their frees). An allocation is tagged with the class of the `mem::Scope` that
is open where it is made, and is `other` if none is open. A free of a pointer the registry never saw counts in
`mem_untracked_frees`. That should stay 0: anything else means a raw `cudaMalloc` or `hipMalloc` skipped the funnel.

### Metal (`src/serve/metal_serve.mm` over `backend/metal/`)

Metal has its own server, and its buffers are reference-counted Objective-C objects (ARC). Here a leak is a retain
cycle or a cache that never evicts, not a missing free. Its `/metrics` gives the process footprint, threads and open
descriptors, plus `gpu_memory_used_bytes` (the device's `currentAllocatedSize` for this process), and the running and
queued requests that mark idle points. The soak rule
applies to these series as it does on the other backends. The per-class counters are CUDA and HIP only.

## The counters

`GET /metrics` (Prometheus text) carries these, each labelled with `model_name`:

| series | what |
| --- | --- |
| `ragon:mem_live_bytes{kind,class}`, `ragon:mem_live_objects{kind,class}` | live allocations by kind (`device`, `pinned`, `pool`) and class |
| `ragon:mem_untracked_frees` | frees of pointers the registry never saw |
| `ragon:gpu_handles{handle}` | live streams, events and instantiated graphs |
| `ragon:engine_objects{kind}` | the engine's bounded state, from the table above |
| `ragon:session_objects{slot,kind}` | per slot: history tokens, graphs, shadow records, KV pages |
| `ragon:grammar_cache{kind}` | compiled grammars cached: entries and bytes |
| `ragon:http_live_objects{kind}` | request handlers and exchanges alive |
| `ragon:process_resident_bytes`, `ragon:process_threads`, `ragon:process_open_handles` | the process as the OS sees it |
| `ragon:gpu_memory_used_bytes`, `ragon:gpu_memory_total_bytes` | the device, every process's use |

Cost: allocations hit the funnels only at start, at a store eviction and on a cache miss. None happens inside the
decode step. Each one takes one map insert under a mutex. The engine counts (`Engine::memory()`) are a walk over the
slots and stores, estimated at tens of microseconds at 16 slots (not yet timed). It runs on the engine thread once
per request end and once per idle point, never per token. No output changes, because nothing on the sampling path reads a counter.

**Allocation backtraces** (a debug build): `cmake -DRAGON_MEM_BACKTRACE=ON` records the stack of every live
allocation, and `GET /mem_live` returns them grouped by stack with their bytes, largest first. Each allocation then
costs a stack walk, so release builds keep it off.

## The sanitizer target

`scripts/asan_check.sh <build dir> [--cuda] [cmake args]` configures with `RAGON_SANITIZE=ON` (ASan with LeakSanitizer
and UBSan on the host C++), builds, and runs `ctest -L check` with `CUDA_VISIBLE_DEVICES` empty. The check tests carry
`detect_leaks=1` and the suppression file `tests/lsan.supp`, which lists each third-party leak it hides and the
reason. The test `lsan_canary` leaks on purpose and is marked to fail, so a run in which LeakSanitizer is silently off
fails. Device code is not instrumented. The device side is covered by the counters and the leak test.

Findings of the first run (host-only and CUDA builds, 2026-12-07):

| # | where | what | state |
| --- | --- | --- | --- |
| F1 | `serve/mini_http.cpp`, the event-base pool | LSan reported 41 objects (2968 bytes) at exit. The pool's vector was destroyed before the leak check, so the bases it held looked lost. Not a leak while serving. | fixed: the pool is never destroyed |
| F2 | `core/engine.cpp`, the vision timing events | The two timing events (and the embedding allocation) are not released when a CUDA call between their create and destroy throws. Each failed image encode leaks two events. Only after a device error. | listed for its own change |

## The leak test

`bench/leak/workload.py --url <server>` runs identical cycles against a running server. Each cycle opens new keyed
conversations, forks one with `n=2`, drops a stream after its first event and another before any event, resumes a
compacted conversation, and sends a JSON-schema request and a forced tool call. With `--images` it also sends a small
image. After each cycle it waits for the server to go idle and records `/metrics`. The rule, in `bench/leak/rules.py`:
after the warm-up cycles, **no counter may exceed the most it reached during warm-up**. Caches with a cap get 10 %
headroom, because they follow which conversations are resident. A failure names the series, and its class or kind
names the leaking object. Exit 0 means pass, 1 names what grew, and 2 means the server never went idle or has no
counters.

The CPU side runs in `ctest -L check` without a model:

- `leak_cycles` runs the mini_http server through complete, streamed and dropped requests from four client threads.
  Handlers, threads and descriptors must come back to the baseline after every cycle.
- `mem_track` covers the registry.
- `leak_rules` checks the rules on synthetic series and runs `workload.py` against a steady fake server and a leaking
  one.

The GPU row runs the workload against a real server on each backend's box (plan below).

## The soak rule (the release gate)

`bench/leak/soak_sample.py --url <server> --out soak.jsonl` records every series above once a minute for 8.5 h.
`bench/leak/soak_gate.py soak.jsonl --md table.md` applies the rule and writes the soak report's table. The first
hour is warm-up and is not judged. After it:

1. **No counter grows.** The window is split in two. The most a counter reaches at the idle points of the second half
   may not exceed the most it reaches at the idle points of the first half. Capped caches get 10 %. Each half needs
   at least 3 idle points, so the soak's driver has to drain for 2 minutes at least every 30 minutes.
2. **Memory stays flat.** The least-squares slope of the resident memory and of the tracked device bytes stays at or
   under **max(2 MiB/h, 0.25 % of the mean per hour)**. That is about 3.6 times the worst slope of the 0.9.10 8-h
   soaks (resident +0.49 MB/h, private +0.58 MB/h under load), so allocator noise passes and a leak of a few MB an hour
   fails.
3. The record has no gap over 10 minutes and at least 4 samples after warm-up.

`ragon:gpu_memory_used_bytes` (every process's use of the device) and the per-slot series go in the table but are not
gated.

## The GPU rows

One row per backend, each on its own box class and inside the day window. Every row starts by scraping `/metrics`
from the real server: the counters are present and `workload.py` reads them (exit 2 means the format does not
match).

| backend | box | leak test | soak |
| --- | --- | --- | --- |
| CUDA | DGX Spark (GB10) | `workload.py --images`, 2 warm-up and 6 measured cycles, about 30 min | 8 h with `soak_sample.py` and the release soak's driver, then `soak_gate.py` |
| HIP, Linux | Strix Halo (gfx1151) | the same | 8 h |
| HIP, Windows | Strix Halo, Windows | the same | 8 h (the 0.9.10 Windows soak, now with the counters) |
| Metal | Mac Studio M5 Max | `workload.py --metal` (no forks, grammars or images: Metal refuses them), on the process, device and request series | 8 h |

Each row also checks that the counters change nothing: a real-model greedy run with them is token for token the same
as the run before them, and the cost of a count (`Engine::memory()`) is timed at 16 slots.
