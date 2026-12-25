# ragon-engine: Sessions, shared prefixes, prefill and batches

Part of the ragon-engine specification; the index is [README.md](./README.md). Section numbers are those of the single-file `SPEC.md` this was split from (Nov 1, 2026 · revised the same day against Ragon's measured workload), so a citation of the form `§n` or `S§n` in the reports and the code still names the same text.

## 11. Sessions, shared prefixes, prefill and batches

A follow-up message should cost one pass plus its new tokens, and a new session should not recompute what every session shares. Each conversation stays resident as paged FP8 KV (32 KB per token), one DeltaNet snapshot slot (151 MB), the conv window, the token history and the drafter's feature cache. A session at the workload's 25.7k median is about 1 GB, so a 30 GB session pool holds about 30 of them; eviction is LRU and, because there is no separate host memory on this machine, eviction means freeing, not copying.

**Shared prefixes.** On a pure-attention model a prefix cache shares KV pages; on this hybrid it must also have the DeltaNet state at the exact token where the prefix ends, and a state is only available where one was saved. Production's cache mostly did not reuse the prefix every session shares (the agent's instructions, the tool schema and the skills list): the first request of 143 of the 168 recorded sessions reported 0 cached tokens and recomputed a median of 14.7k tokens, 40% of all prefill work, 9–13 s before the first answer. `ragon-serve` saves a DeltaNet checkpoint (151 MB FP32, or 75 MB BF16 once the quality gate allows it) at every message boundary of a prefill and keeps the ones that more than one session reaches, keyed by a hash of the token prefix, in a store of about 2 GB. A new session that starts with a stored prefix copies the checkpoint into its slot and prefills only what follows: its task text, typically 1–2k tokens, ≤ 1 s.

**The follow-up path.** The new message's tokens are appended to the resident state in the same work that produces the first output token. On the workload a warm request brings a median 297 and a mean 513 new tokens (tool output, mostly): at ≥ 3,000 tokens/s that is 0.1–0.2 s of prefill plus one decode pass, ≤ 0.25 s to the first token, against 0.68 s of fixed cost today.

**Prefix stability.** Qwen3.8 keeps earlier thinking blocks in the history by default (`preserve_thinking` on), so a conversation's token prefix does not change between turns and the cache extends cleanly. If a client turns `preserve_thinking` off, the template strips earlier thinking and the prefix changes; the runtime then re-prefills the stripped assistant turn in the background as soon as a turn completes, a few hundred tokens of compute-bound work, before the user's next message arrives. The same check guards tool results and system-prompt edits: the runtime compares the new token prefix with the stored one and re-prefills from the first divergence, starting from the nearest saved checkpoint.

**Prefill.** Long prompts are compute-bound: 48.7 GFLOP per token, so a few hundred tokens are still one weight-bound pass (about 75 ms) and 32k tokens are about 1.6 PFLOP, 11 s at 3,000 tokens/s. Prefill runs in chunks of up to 8,192 tokens through the {256–2048}-row kernel instances, the NVFP4 FFN with FP4 activations as the checkpoint is calibrated, the FP8 projections with FP8 activations; DeltaNet layers use the chunked parallel form of the delta rule (64-token chunks); attention layers use a FlashAttention-style kernel that writes FP8 KV directly. The chunk size keeps activation scratch at a few hundred megabytes and lets a long prefill be interrupted by a running decode step.

**Batches.** Two to four agents at once is how Ragon runs overnight: SWE-bench runs two instances, refine runs a study and a fix, Night Shift and subagents add more, and a paired node is one more lane. On a bandwidth-bound machine those sequences can share one weight pass: the step reads the weights once and each sequence adds only its KV, its DeltaNet state and its rows. The scheduler forms a batch whenever more than one sequence is decoding, gives each 16 draft rows (plus a lookup branch on a long match), and keeps a prefill chunk from stalling decodes by interleaving it between steps. Production today runs two streams at 27.4 tokens/s each; the target is ≥ 175 tokens/s aggregate for four ([section 7](./DREAMFERENCE_RAGON_ENGINE_OVERVIEW.md)).

**Images.** The vision encoder runs only at prefill for requests that carry images, in BF16, and its visual tokens take M-RoPE positions; everything downstream treats them as ordinary tokens. Video is out of scope for the first release.

**Long context.** The native 262,144 tokens are supported; the KV read then dominates the pass (8.6 GB in FP8), so decode slows to roughly a third less than the table's rows. A 4-bit KV option for sessions above 64k tokens is the mitigation, measured in M5. YaRN to 1M tokens is possible with the model card's `rope_parameters` override, costs 33 GB of KV per session, and is deferred.

### 11.1 Automatic prefix sharing (0.9.10, off by default; opt-in with `--auto-prefix`, paged pool only)

This subsection holds only with `--kv-pages`. Without pages the engine behaves as before, byte for byte. The reclaim order and the state arena that serve it are in [BATCHING §5.3](./DREAMFERENCE_RAGON_ENGINE_BATCHING.md).

**The goal.** A conversation that loses its slot should not lose its work. Today a session that gives up its slot (slot reuse) or its pages (pool pressure) drops its KV and its state together, and its next turn prefills from scratch: a 100K conversation that came back under load waited 620-687 s for its first token, with 0 tokens cached. Slot reuse, not pool pressure, caused most of those losses. With automatic prefix sharing the conversation is *parked* in the prefix store instead, and its next turn finds it there.

**Two paths, one mechanism.** Ragon's own client keeps the explicit true fork: a fork maps its parent's pages and copies the parent's state. Every other client, and every conversation that comes back, is served by automatic matching against the prefix store. Both paths hold pages through the same per-page reference count. A page that more than one holder maps is never written; the writer copies it first. A conversation can be forked, matched automatically and partly evicted, all at once, and every holder still reads exact KV.

**Terms.**
- *State.* The DeltaNet and convolution state at one position, FP32, about 157 MB. A state is captured only by a prefill, never after a decode step, and only at a multiple of 32 positions. KV past the deepest state on a path cannot be resumed from.
- *Rung.* A node end in the prefix store that holds a state.
- *Segment.* A rung together with the KV pages between it and the rung before it. It is the unit that eviction removes.
- *Parked conversation.* A path in the store whose last rung is a former session's state, kept after the session gave up its slot.
- *Shared node.* A node with two or more children, or one that two or more conversations matched.

**Where rungs come from.** All are captured during a prefill:
1. the first two message ends and the branch point, as before;
2. a *ladder* rung at every multiple of `--prefix-rung-tokens` (default 16384; a multiple of 64, so a rung starts a page);
3. *window-rung candidates* (below);
4. the *end rung*, at the session's last state, copied into the store when the session is parked.

Ladder rungs and window candidates are captured inside the pass, into a store buffer reserved before the pass starts. They do not end a chunk, with two exceptions, each at most once per pass: a chunk that holds both the session's own state point and a rung ends at the rung, and a chunk that holds two rungs ends at the first. If the store has no room for a buffer, the pass gets no rung there and runs unchanged. A buffer that is reserved and not yet attached cannot be dropped; if the pass is cancelled or fails, the buffer is released. With automatic sharing on, rungs past the old 32,768-position limit are kept.

**The window rung.** A resume from the store may not start later than 2048 positions before the end of the prompt, because the drafter needs the target's hidden states for those last 2048 positions. The end rung meets that limit only when the returning turn adds at least about 2048 tokens. The *window rung* meets it always: it is the deepest rung a conversation's own passes left at or below `L - 2048`, where `L` is the length of its last prompt. Candidates come from two places:
- a pass that covers `w = L - 2048` (rounded down to 32) captures a state there;
- a pass that starts above `w` (a short turn, under 2048 new tokens) first copies its start state, the session's state at the end of the previous prompt, into the store. It skips this when the start lies within 512 positions of the previous candidate.

Without the second kind, a run of short turns would let the window rung fall further behind every turn. The conversation's window rung is its deepest candidate at or below `L - 2048`. At most four candidates above it wait for a later, shorter return. Candidates below it become ordinary middle rungs. While a conversation's end rung and window candidates are held, any return re-prefills at most about 4.7K tokens (4672), the new tokens included.

**Park.** When a session gives up its slot or its pages, and it has a valid state, it is parked instead of dropped:
1. its history up to its last state point is inserted into the store, with a cut there. Most of the path is already in the store from its earlier prefills, so park matches that and adds at most the last run;
2. the session's state is copied into a new end rung. If the store cannot make room for it, the path is trimmed back to its deepest remaining rung (normally the window rung);
3. when the drafter ring is kept (an optional step, below), it is copied too;
4. the session's page references are released. Pages wholly past the last state point hold KV written by decode steps; they are freed at once. The page that holds the last state point stays with the store, but its positions at or past that point are never read as resumable KV;
5. the slot is free. `ragon:session_parks_total` counts the park.

Park costs one 157 MB device copy (about 1 ms), plus the ring when it is kept. No KV moves.

**Reattach.** It is not a special path. The returning prompt matches the parked path like any stored prefix, the store maps the path's pages into the session, and the session resumes at the deepest rung `r` that is at most the matched length, at most `L - 1`, and at most `L - 2048` unless that rung's drafter ring is kept. Every position from `r` on is recomputed. A match that ends inside a page maps that page and copies it before the first write, one 4 MiB copy. `ragon:session_reattaches_total` counts a resume from a parked node. The answer decoded after the last prompt is always recomputed, because KV written by a decode step is never reused. The expected cost for a returning 100K conversation, with `D` the answer decoded after its last prompt and `U` the new turn:

| What is still held | Resumes at | Re-prefilled |
| --- | --- | --- |
| everything, drafter ring kept, `D` up to about 6.1K | end rung | `D + U` |
| everything, no ring, `D + U` at least 2048 | end rung | `D + U` |
| everything, no ring, `D + U` under 2048 | window rung | at most about 4.7K tokens in all |
| trimmed to rung `r` | `r` | the rest of the prompt after `r` |
| only the shared beginning | the beginning | all but the system prompt and the tools |

**The drafter ring (optional).** At park the session's drafter ring (8,224 positions, about 168 MB) can be kept with the end rung. A reattach to that end rung then needs no 2048-position margin, provided the ring still covers the 2048 positions before the rung, so for an answer of up to about 6.1K tokens. A longer answer falls back to the window rung. Rings are the first states the store drops.

**Forks in the same store.** A fork maps its parent's pages up to the parent's length, copies the parent's state and resumes at the parent's last state point. The page holding that length is copied, not shared. A fork reads no position at or past its resume point before it rewrites it. A parked fork is just another path that shares its beginning with its parent's path.

**Scope: global.** The owner ruled on 2026-11-29 that sharing is global: every user and every session on a node shares one store. A request's scope is its adapter, combined as today with the `X-Ragon-Share-Scope` header when a client sends one. A request with neither lands in scope 0, which everyone shares. The adapter must stay in the scope: KV computed under an adapter differs from base KV, so sharing it would change output. The header stays honoured as a voluntary partition. A match never crosses a scope. The timing side channel is accepted: a prompt whose beginning someone else sent gets its first token sooner, and that difference is visible only at rung and match granularity. The gate needs no change. The Metal server, which has no page pool and refuses adapters, applies the header's rule to everything it keeps: its session slots, their snapshots and the saved conversations of `--reopen DIR`. One prompt in two scopes is therefore read twice, holds two slots and is saved twice.

**Images.** An image token is its image's content-hashed id, so a token-exact match is image-exact: two prompts that differ only in an image diverge at that image's first token, and the same image twice matches through it.

**Output does not change.** Every resume, whatever its source (the session's own state, a donor session, a fork or the store), uses a state captured by a prefill at a multiple of 32, KV written by a prefill of the same tokens at the same positions, and recomputes every later position. That is what exact resumes already do. Parking only holds an exact source longer. For any request sequence and any pool size, at temperature 0 and a fixed seed, automatic sharing on and off give the same tokens and logprobs. The check runs at a pool small enough that parks, trims and reattaches happen, and it fails if those counters stay at 0.

**The switch.** Automatic prefix sharing is off by default in 0.9.10; it is opt-in with `--auto-prefix`, which needs the page pool (the server refuses `--auto-prefix` without `--kv-pages`). `--no-auto-prefix` (the default) keeps the earlier behaviour: no rungs past 32,768 positions, no park, a session's eviction drops the whole conversation. Explicit forks and the store's shared beginnings work either way. `RAGON_AUTO_PREFIX=0` or `1` overrides both flags. `--prefix-rung-tokens 0` turns off the middle ladder only; window and end rungs stay. `/v1/models` lists the feature `"auto-prefix"` when it is on.

**Counters** (`/metrics`): `ragon:prefix_hit_tokens_total{source="own|fork|donor|tree"}` and `ragon:prefix_hits_total{source}` (`sglang:cached_tokens_total` stays their sum), `ragon:kv_shared_pages`, `ragon:kv_tree_pages`, `ragon:prefix_states`, `ragon:session_parks_total`, `ragon:session_reattaches_total`, `ragon:reattach_reprefill_tokens_total`, and the eviction counters listed in BATCHING §5.3.
