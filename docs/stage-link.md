# The stage link: wire format and protocol (advisor engine, N stages)

The advisor engine runs a model's layers in stages on separate boxes. Stage 0 holds the API front, the embedding and
the first layers; stage N-1 holds the last layers, the head and the sampler. The stage link carries a conversation's
hidden rows from stage to stage and the sampled tokens back to stage 0. It knows nothing of the model: a row is
`row_bytes` opaque bytes (GLM-5.3-Flash: `4 x 4096` BF16 = 32,768 B, design note `glm53-advisor-seq.md` section 4).
The code is `src/link/`; `tools/ragon_link_probe.cpp` is the measurement setup runs. This note extends section 5 of
the design note; where they differ, this note is the protocol.

## 1. Transport and keys

- TCP, `TCP_NODELAY`, keep-alive, inside **mutual TLS 1.3 from the first byte** (OpenSSL 3; AES-256-GCM or
  ChaCha20-Poly1305). There is no plain-text mode, in tests either (owner ruling: the link is always encrypted;
  this replaces the design note's "M1 without TLS"). One exception: between two DGX
  Sparks the bytes of `ROWS` may go over a direct cable, unencrypted (section 8). Everything else stays in TLS.
- Each stage proves an Ed25519 key, the node pairing's kind (`ssh-ed25519`, OpenSSH private key file); its TLS
  certificate is made in memory from that key at start. Each stage pins its peers' raw public keys (a file of
  `ssh-ed25519 AAAA...` lines). The handshake fails, before one application byte is read, when the peer's key is not
  pinned. The engine takes both as arguments (`--link-key`, `--link-peers`); advisor setup writes them from the
  pairing, the engine never reads the node's records.
- The advisor runtime is a chain: stage `i` listens for stage `i-1` and dials stage `i+1`, and the last stage dials
  nobody. Every connection carries both directions, so no direct connection from the last stage to stage 0 (and no
  host routing) is needed. The dialer reconnects by itself (50 ms, doubling to 2 s). The ring form (stage N-1 dials
  stage 0) remains only in the stand-in used by the link tests (`src/link/standin.cpp`).
- **Questions on the same port.** A stage of the Mac chain (section 5) also answers its two neighbors on its `--listen`
  port, from before its load on, while it waits for the next stage, and beside a running link. The first bytes after the
  handshake decide: `GLMS` starts the link's frames, anything else is one ASCII line that ends in LF, at most 64 bytes with
  it. `advisor-record` LF is answered by the bytes of the file `--record` names, 1 to 16,384 of them, read anew each time and
  not looked into, or by `not ready` LF when there is no such file, it is empty or it is larger. `advisor-probe N` LF, N
  decimal without sign or leading zero from 1 to 67,108,864, is answered by N zero bytes. After either answer come TLS
  `close_notify` and the end of the connection. Any other line, one that is not whole 5 s after the connection, and a
  probe beside another one end the connection without a byte.
  An answer of which the stage's socket takes no byte for 5 s is cut off, and the client asks again. That is the only
  progress the stage sees: not whether the client has read or received a byte, and not why none went out. A client that
  reads nothing causes it, once the socket's buffers are full, and so do link frames that leave the answer no turn.
  Up to 16 connections ask or are answered at once, and none waits for another's bytes. The next stage's key
  (`--next-link-peers`) may ask and may not open the link. A `HELLO` that comes before the stage can serve is closed without
  a reply, and the dialer tries again. The wire version stays 1.
- An answer's bytes wait for the link's. The thread that writes the link's frames writes the answers too: one write of at
  most one fragment, only when no frame is queued, and then it looks for frames again. So a frame waits for at most one
  fragment of a probe. This holds for the connection to the previous stage. A middle stage's connection to the next stage
  has a thread of its own: its frames wait for no probe and share the network with one.

## 2. Frames

Every frame is a 40-byte little-endian header and `bytes` of payload (the design note's header, `reserved` now `seq`;
`HELLO` and `HELLO_ACK` are frame 0 of each direction):

| off | field | |
|---|---|---|
| 0 | `magic u32` | `'GLMS'` |
| 4 | `ver u16` | 1; a different version is refused at `HELLO` |
| 6 | `kind u16` | below |
| 8 | `flags u32` | `MORE` (another fragment of the message follows), `FINAL` (stage N-1 runs the head and samples), `DRAFT` (rows after the first are drafts), `EOS`, `STOP`, `RESUME` (an `OPEN` whose first chunk may start at any position up to its `step`), `CABLE` (`ROWS`: the payload does not follow, it comes by the direct cable, section 8) |
| 12 | `session u32` | 0 for link frames |
| 16 | `epoch u32` | the connection's number, set by the dialer's `HELLO`; every frame of the connection carries it |
| 20 | `seq u32` | frame counter per direction, from 0 on each connection: a lost, repeated or reordered frame is a protocol error |
| 24 | `step u64` | the position of the first row (ROWS), the position answered (TOKEN, ACK); `PING`/`PONG`: send time in ns |
| 32 | `rows u32` | rows in this frame (ROWS), tokens (TOKEN) |
| 36 | `bytes u32` | payload bytes of this frame (at most one fragment, 256 KiB by default) |

Link frames (never fragmented, no credit): `HELLO`, `HELLO_ACK` (identity: wire version, build, manifest sha256, row
bytes, stage index and count, session window, largest message; any mismatch closes the link with
`pair_version_mismatch`), `PING`, `PONG`, `CREDIT` (session, `step` = bytes returned), `BYE`, `CABLE` (section 8; only to a peer whose `HELLO` named the cable).
Session frames: `OPEN` (one JSON object, `step` = the starting position, 0 without `RESUME`: the pair sends `{"prompt_tokens":N}`, with
drafts `{"prompt_tokens":N,"draft":K,"context":C}`, a newline and the N prompt ids `u32` LE, where C is the driver's
context, so the head drafts only what fits in the smaller of its own and C; the top-level members `prompt_tokens`,
`draft` and `context` appear at most once, as integers of 1 to 9 digits; other members are skipped; every string is
valid UTF-8 and its `\u` escapes decode to Unicode (a surrogate only as a pair); no `draft` means no drafts, nor does
an empty payload, and then only JSON whitespace follows the object; anything else is refused with `ERROR`; a named N
is 1 to the context (with drafts the smaller of the receiver's and C; `ERROR` `context_limit` above it) and K at most
what the receiver was loaded to draft (`ERROR` `unsupported` above it; a receiver without a draft layer drafts none); with
`RESUME`, `step` is the largest position the session may resume from and the JSON is the reuse offer of section 7),
`ROWS` (`rows x row_bytes`), `ACK` (a non-final chunk is done), `TOKEN` (`rows` picks of 16 bytes: the token id `u32`, its logit's lead over the runner-up `f32` and an FNV-1a digest `u64` of the row's F32 logits; `link/frame.hpp` `Pick`), `CANCEL`,
`CLOSE`, `ERROR` (`u32` code + text).

## 3. Messages, fragments and order

- A message larger than one fragment travels as fragments with `MORE` on all but the last; a ROWS message is one
  chunk, and its fragments are whole numbers of rows with their own `step` and `rows`, so every fragment is checkable
  on its own. The receiver hands the stage whole messages (a prefill chunk of 2,048 rows is 64 MiB in 256 fragments).
- Fragments of different sessions interleave; a session's messages never do. The sender sends link frames first, then
  the session whose head message has the fewest bytes left: a 33 KB decode row of one conversation waits for at most
  one 256 KiB fragment of another's prefill (52 ms on a 5 MB/s link, 0.25 ms on 1 GB/s), never for the whole chunk.
  `OPEN`s are the exception: they go in the order of their session numbers. The sending link numbers a conversation
  and queues its `OPEN` in one step (`Link::open`: nonzero, increasing, each number given once, also when queueing
  fails), and of the queued `OPEN`s only the oldest may be written; a later one starts after that one's last byte.
  Other sessions' messages and link frames still pass between its fragments, and no answer from the peer is awaited.
  So `OPEN`s complete at the receiver in increasing order: a number at or below the last one it saw is never a new
  conversation. Each forwarding stage allocates a number on its outgoing link. An explicitly numbered `OPEN` must
  exceed the last number on that connection. When the numbers are used up the sender ends the connection and starts again at 1 on the next.
  The kernel takes a write only while less than one fragment waits unsent in it (`TCP_NOTSENT_LOWAT`): bytes already in
  the kernel are past this order, and its default buffer of up to 4 MiB would be 0.8 s on a 5 MB/s link.
- The receiving link checks what the bytes alone show, before any stage sees them: version, epoch, frame counter, known
  kinds and flags, direction (`OPEN`, `ROWS`, `CANCEL`, `CLOSE` go down the stages; `ACK`, `TOKEN`, `ERROR` only
  reach stage 0), a nonzero session, one message's fragments (same kind, flags and, but for ROWS, `step` and `rows`),
  the frame, message and window sizes, and a ROWS chunk's shape (at least one row, `bytes` = `rows x row_bytes`, each
  fragment starting where the last one stopped and ending at a representable position). A violation is a bug: it closes the connection and ends every
  session on it. The link does not know which sessions are open or where they stand; the stage judges that. It counts
  only the sessions it holds something for (section 4).
- Positions are explicit. After a chunk without `DRAFT` ending at `e`, the next chunk starts at `e`. After a `DRAFT`
  batch `[p, p+M)`, the next chunk starts in `[p+1, p+M]`: every stage drops its state past that start (the rejected
  drafts) without a frame of its own, stage 0 before it runs the next batch and the stage with the head before it
  answers this one, so its one set of rollback states serves every conversation. Stage 1 of the pair holds a chunk to
  this, and after a `DRAFT` batch to the one start that follows from its own picks (`p + 1` + the drafts kept); any
  other start is answered by `ERROR` `protocol` and ends that session alone.

## 4. Flow control and liveness

- Credit per session: a session may have at most `session_window` payload bytes (default 64 MiB, at least the largest
  message) sent but not yet taken by the receiving stage; the receiver returns credit as the stage takes messages.
  A full window blocks only that session's sender (back-pressure); other sessions keep moving.
- A connection holds at most 256 sessions and 1 GiB of messages that the stage has not taken, each message counted as
  1 KiB beside its bytes. A session is held while a message of it is begun or waits, or while its credit or an answer to
  it waits for the peer. One frame more ends the connection as a protocol error, before anything of it is kept. A driver
  has 4 conversations at a time and waits at least 30 s for an answer, so a stage that takes nothing meets these limits
  after minutes: 4 full windows a minute reach 1 GiB in the fourth, and small ones 256 sessions after half an hour.
  Answers that the driver ends itself before their first chunk are not held to that time.
- `PING` every 500 ms, answered by `PONG` (the round trip is measured all the time). At most 8 of each wait for a
  socket that is full; then the newest takes the place of the last one waiting, so they never pile up for a peer that
  does not read, and the `PING` whose place was taken gets no answer. A connection with nothing received for 3 s is
  dead.
- A dead or failed connection (TLS error, protocol error, timeout, peer gone) fails every session that crossed it:
  stage 0 answers those requests with `advisor_peer_lost`, every stage drops their state, nothing is retransmitted or
  resumed (owner ruling: fail the answer cleanly, Ragon never blocks). New conversations go out as soon as the dialer
  is connected again.

## 5. N stages and the waiting box

OPEN, ROWS, CANCEL and CLOSE go down the chain (a middle stage runs its layers on ROWS before it forwards them); ACK,
TOKEN and ERROR go back up it hop by hop, N-1 -> ... -> 1 -> 0, on the same authenticated connections. A relayed reply
keeps its kind, flags, step, rows and payload; only the session number and the link's own epoch and seq are the hop's.
Any other session frame from below ends the connection. CREDIT, PING, PONG and BYE belong to one connection and are
never relayed.

An N-stage chain opens a conversation with the offer of section 7 naming no points: the last stage's empty `ACK` 0
comes back through every hop, so stage 0 computes nothing before all stages admitted it. A side that dialed takes only
replies and a side that listened takes only requests, except in the stand-in ring, whose return connection runs from
stage N-1 to a listening stage 0.

In the stand-in ring (`ragon-link-probe`) frames only flow forward, `0 -> 1 -> ... -> N-1 -> 0`: stage 0
reserves a mailbox on the return connection. OPEN carries its number in `rows` and its epoch in the JSON
`reply_epoch` field. Stage N-1 sends TOKEN, ACK or ERROR to that address. An empty CANCEL just releases state.
A CANCEL carrying an error code releases state along the chain and the last stage returns ERROR. When a stage cannot
open the next hop there is no return path for that conversation, so it ends the upstream connection.
Several conversations are in flight at once, each at one stage at a time: while stage 1 runs conversation A,
stage 0 runs B (ping-pong), so neither box waits. A drafted step is one ROWS message of `M` rows with `DRAFT`
(`4 x 32 KiB` = 131 KB for M = 4); stage N-1 samples every row and answers one TOKEN frame with the M tokens; stage 0
keeps token `j` while the draft fed at row `j+1` equals token `j` (sample, then compare: the same tokens as without
drafts), and the next step's position tells every stage how many rows to keep.

When a middle stage is lost, both neighbours drop the sessions that crossed it, and stage 0 answers those requests
with `advisor_peer_lost`; nothing is replayed. Once the middle stage runs again it first connects downstream, then
listens upstream, and stage 0's dialer reconnects, so the next conversation runs. The engine only
reconnects: it does not start a lost stage's process again.

Two switches, both off by default, open the split runs with `--stage-cuts`. `[features] advisor_windows_pair` opens
every split, one cut or more. `[features] advisor_mac_chain` opens the Mac chain preview (three stages on the Mac
minis): it opens more than one cut without the other switch, and while it is on, more than one cut always runs as the
Mac chain, where the pair tool refuses `--peer` and `--next-link-peers` on the last stage and `--listen` on stage 0.
Every other split ignores those options. The launcher (`scripts/advisor_pair_launch.py`) and the pair tool each refuse
cuts that no switch opens.

On the Mac minis each stage is one `ragon-mac-stage` process (`src/advisor/mac_stage_chain.cpp`), with the pair tool's
option names. The cuts are fixed (layers 0-15, 16-31 and 32-47), a row is four streams of 2,560 BF16 values (20,480 B)
and every folder needs its own shards, `config.json`, `model.safetensors.index.json` and, for the stop tokens, the
checkpoint's `generation_config.json`:

    ragon-mac-stage --stage 2 --ckpt DIR --link-key KEY --link-peers STAGE1.pub --listen ADDR:PORT [--record FILE]
    ragon-mac-stage --stage 1 --ckpt DIR --link-key KEY --link-peers STAGE0.pub --listen ADDR:PORT \
        --peer STAGE2:PORT --next-link-peers STAGE2.pub [--record FILE]
    ragon-mac-stage --stage 0 --ckpt DIR --link-key KEY --link-peers STAGE1.pub --peer STAGE1:PORT \
        (--tokens IDS[;IDS...] --max-new N | --prompts FILE.jsonl --tokenizer TOKENIZER.json [--efforts low|high|low,high]
        [--max-new N]) [--out FILE.jsonl]

`--layers` and `--stage-cuts` may say the split again and are refused when they name another one. An option a stage does
not take is refused by name. `tests/tools/mac_stage_options.json` is the list the node agrees to.

A prompt line is `{"id", "messages"[, "tools"][, "render"]}`. Stage 0 renders it with the ChatML template that the
checkpoint ships, at each effort (`high` is the template's `xhigh`), and `render` holds a reference's hash of the ids.
Each answer is one JSON line: on stdout, or appended to `--out`, where what the same run answered already is skipped.
With `RAGON_ADVISOR_STREAM_IDS=1` and no `--out`, each token's id is a line of its own as soon as it is chosen, before
the answer's line. A failed answer goes to stderr, and a streaming run ends with it. The pair tool (section 7) does the
same through the same code (`src/advisor/stage_output.hpp`).

Nothing that is written keeps the model or the link from being released. Every line, answer or message, goes into a queue
of at most 8 MiB (an answer at the default context is under 4 MiB), and threads of their own write it, so a caller that
reads slowly holds up no token; at 8 MiB unread the decode waits. When all is computed, the model and the link go first,
and then the program waits for its caller. This is so with and without `RAGON_ADVISOR_STREAM_IDS`. A caller that reads,
however little at a time, gets every line in order. After 5 minutes in which something waited for it and it took not one
byte, also in the middle of an answer, stage 0 says so on stderr and ends with 3, and the unread rest is lost: a run whose
answers are read much later needs `--out`. Messages on stderr that nobody reads cost no answer: beyond 8 MiB unread they
are left out, and the program's last line says how many. A failed answer's record that is larger than that by itself is
still taken, one at a time; it is left out and counted too when there is no memory for it. Linux says how many bytes of
a pipe are unread. macOS and Windows do not, so a full pipe gets single bytes there, each of which goes through when one
is read. For a socket or a terminal a write that went through counts.

With `RAGON_ADVISOR_STREAM_IDS=1` a caller that is gone fails the answer: stage 0 sends `CANCEL`, the next stage drops the
conversation, and the exit code is 3. That is seen when an id is written, so not during a prompt's prefill; a caller that
stops a question there ends stage 0's process, and the lost link then ends the conversation. Without it, the run ends at
the next answer's line. With `--out` nothing is streamed and stage 0 cannot tell that a caller has gone: ending its
process is the only way to stop such an answer.

It ends with 0 when every question is answered, 1 for a file it cannot use, 3 when an answer failed, the next stage
is not there or the caller left or read nothing for 5 minutes, 5 when `--out` or `render` belongs to another run, 64 for
wrong options and 75 when it is switched off or the Mac has too little memory.

Start the last stage first: stage 1 prints `stage 1 listening on port P` only once stage 2 has let it in, so that line
means the rest of the chain is there. `--up-wait S` (900) is how long a stage waits for the next one.
It is also how long the last of three or more stages waits, from its own `listening` line, for the one before it to connect
for the first time; it then ends with 3, so a middle stage that never came leaves no model loaded behind it. Once it was
connected the last stage stays until it is told to end, also when that connection is lost: a failed middle stage is started
again, with those before it, at any later time. No other stage has such a limit. A middle stage dials before it loads, but
after it has checked its files: a failed check must not count as having come. So the last stage's `--up-wait` must cover
that check (it reads all of the stage's weights when there is a manifest of a pack) and the time between two setup calls. The
row's width a middle stage names when it dials is held against the loaded model's, and the stage is refused if they differ.
Stage 0 waits once for each outage: the questions left when that wait
ends fail at once with `advisor_peer_lost`, until the link has been up again. In the pair tool (section 7),
`--question-wait S` (30, or `--up-wait` if that is shorter) bounds how long a question can wait for its own link before
starting an answer; `scripts/glm53_pair_run.sh` gives its batch 900 seconds, so a restarted stage can load again.
`--up-wait` still governs stage startup, and a question already being answered uses the usual link rules.
Every stage listens on its `--listen` port before it loads and is refused at once when the port is taken; until the rest
of the chain is there it only answers questions (section 1) and closes a `HELLO` without a reply. `HELLO` compares
the program's sha256 and the two model files that are whole on every Mac, so all three run the same copied binary.
Stage 0 sees its own hop only: while the hop after it is down, every question fails at once with `advisor_peer_lost`.

## 6. The link check setup runs (`ragon-link-probe`)

`ragon-link-probe serve` on stage 1 runs an echo stage over the same code; `ragon-link-probe check` on stage 0
measures over the encrypted link (`src/link/check.cpp`, `measure` and `judge`): 400 single-row steps (33 KB out, one
TOKEN back), 400 four-row steps (131 KB), the round trip of `PING` while the steps run, and the goodput of 4 MiB chunks,
two in flight, for 5 s; `PING` in that time is the round trip of a full link. `--idle S` first sends nothing for so long and
adds the idle round trip; `--idle` and `--seconds` take 0 to 900. `--reconnects N` ends the connection N times at the end and times the dialer's return; one that takes over 10 s is a loss. `--row-bytes` (both sides) measures another model's row: 20480 for the Mac chain, whose 4 MiB chunk
is then 204 whole rows. The verdict's limits stay those of the 32,768 B row. Both commands run on Linux, macOS and Windows. Bytes on the wire are TCP payload bytes (TLS records included) read from the kernel. Verdict, fixed before the first measurement (spec section 3.4):

- **refused**: goodput below 5 MB/s, or the 33 KB step's p99 above 80 ms, or a step lost; exit code 4.
- **good**: goodput at least 100 MB/s and the 131 KB step's p99 at most 2.5 ms (a wired gigabit link or better).
- **usable**: anything else (a healthy Wi-Fi link); exit code 0 as for good, the verdict line and `--json` say which.

The per-token cost it prints: one decode token costs the 33 KB step's round trip; a drafted 131 KB step costs its round
trip divided by the accepted tokens, between that round trip (1 accepted) and a quarter of it (4 accepted).

## 7. The pair (advisor milestone 1: `src/advisor/pair.hpp`, `tools/ragon_glm53_pair.cpp`)

Stage 0 runs the greedy loop: it renders and tokenizes the prompt, prefills in chunks of `--max-chunk` rows sent back
to back (stage 0 computes chunk k+1 while stage 1 computes chunk k; every chunk but the last is answered by `ACK`;
in pieces of at most 512 rows while another conversation is under way, whose next token waits for the pieces before it),
then sends one row per step with `FINAL` and takes the `TOKEN` pick until a stop token (the model's
`generation_config.json` `eos_token_id` set) or `--max-new`. Stage 1 holds the remaining layers and the head; it runs
the head on the last row of a `FINAL` chunk only. A row is the stream tensor `[4][4096]` BF16 as the layers leave it,
so two stages compute exactly what one process with every layer computes: the tool run with every layer in one
process (`--layers 0-L`, no `--peer`) is the comparison, token for token and digest for digest. Stage 1 answers a
chunk that does not start at the conversation's position with `ERROR` and drops that conversation; a lost link fails
the answer on stage 0 with `advisor_peer_lost` and the next prompt goes out when the dialer is connected again.
`HELLO`'s build names the binary's sha256 and its manifest the checkpoint (revision and digest), the cut, how the
stage holds the checkpoint's BF16 matrices and `--max-chunk`, so stages of different builds, splits, weights or chunks
never pair. `--weights`
sets the last, `bf16` (the default: as the checkpoint stores them) or `w8` (8 bits a weight, the Windows pair's
packing; `docs/glm53-advisor-seq.md` section 6 says when it pays off), the same on both stages: the two give
different answers, so the run identity below names it too.

Stage 0 answers one question at a time, or up to four at once with `--conversations N` (`Driver`'s `conversations`;
above 1 only with `RAGON_ADVISOR_BATCHING=1`, the switch `[features] advisor_batching`, and not with `--stage-cuts`; with
`RAGON_ADVISOR_STREAM_IDS=1` only with `--out`, because the ids of several answers would be mixed on stdout). They take turns run by run and never share a run, so each answer has the tokens, picks and
digests it has alone. While stage 1 runs one conversation's rows, stage 0 runs another's: two that both write finish
in little more time than one, at the pace each has alone. A conversation keeps at most two prompt chunks unanswered
then and stage 0 is given to them in the order they ask, so a step of another one waits for at most one chunk of each
prompt that is being read on stage 0, and two on stage 1. Stage 0's plan counts
the state of N conversations, each with its own rollback states: which drafts were rejected is known here only after
stage 1's answer, when other conversations may have run. A question beyond N waits for a place. One that fails or is
cancelled ends alone. A cancelled one first takes the answers of the chunks it sent, since a `CANCEL` behind queued rows
could reach stage 1 after the next conversation's `OPEN`. One that fails does not wait: with four at once and its rows
still queued, the next `OPEN` can then be refused with `oom`. A lost connection fails all of them, and the next one comes up when each
has closed its session.

Stage 1 holds at most four conversations per connection (each holds
its cache); one more `OPEN` is answered by `ERROR` `oom`. With `--draft` and `--reuse-mb` together, the second box holds
two conversations at a time instead of four; a third is refused with `oom` until one ends. With one of the two options,
or neither, it holds four. The number is the same for every conversation, with drafts or without, and the memory plan
counts exactly it. More than two questions at once with both options therefore need `--conversations N` on stage 1 too,
which then holds and plans N. The link manifest names N in that case, so a stage 1 that was not told does not connect.
Stage 1 admits or refuses every `OPEN`, `ROWS`, `CLOSE` and
`CANCEL` by one function per kind (`src/advisor/admission.hpp`) that reads the message in place against the loaded limits
and the conversation's state, allocates nothing, and comes before anything is copied, opened, restored, rewound or run.
The first of these passes that fails gives the `ERROR`'s code, so a request that is wrong in two ways always gets the
same one:

1. `protocol`: the form (the rules of section 2 and of the offer below, a drafted prompt's ids below the vocabulary, also in
   an offer) and
   the place in the conversation. `ROWS` start at the committed position; the prompt's chunks carry no `DRAFT`, never
   pass the named length and carry `FINAL` exactly at it; a decode step is `FINAL` with one row and the drafts the last
   `TOKEN` offered, `DRAFT` exactly in a conversation with drafts. `CLOSE` and `CANCEL` have no flags, step, rows or bytes.
2. `context_limit`: the prompt or the rows' end past the context (with drafts the smaller of the receiver's and C).
3. `unsupported`: K above the drafts stage 1 was loaded for, more rows than its chunk, or an offer that names points to
   an intermediate stage of a chain (it runs every conversation from position 0). A stage that drafts K a step
   needs a chunk of at least K + 1 rows to start.
4. `oom`: no place for one more conversation.

Which function a message reaches follows from its session's state. Stage 1 keeps the open conversations and the greatest
`OPEN` number it has seen on the connection, refused ones included; a number that is not open is *ended* at or below it
and *absent* above it.

| State | `OPEN` | `ROWS` | `CLOSE`, `CANCEL` |
|---|---|---|---|
| absent | admitted, or one `ERROR` | the connection ends (`protocol`) | ignored |
| prompt | the connection ends (`protocol`) | `ACK`, or `TOKEN` at the prompt's end | released |
| decode | the connection ends (`protocol`) | `TOKEN` | released |
| ended | the connection ends (`protocol`) | dropped without an answer | ignored |

A refused or failed request of an open conversation releases it and is answered by one `ERROR`; the others on the
connection go on. A `CLOSE` or `CANCEL` with flags, a step, rows or bytes is such a failure in an open conversation and
ends the connection otherwise. The bytes of every message stage 1 takes return as credit once, also those it drops. When
an `ERROR`, `CLOSE` or `CANCEL` cannot be queued, its sender ends the connection, so the other end releases the
conversation with it; an answer whose `CLOSE` was not queued fails, also when its last token had arrived.
A `CLOSE` or `CANCEL` is never answered, also when the conversation's last work fails there: the answer that has left is right and
stays so. The GPU stage then says one line on stderr with its stage number, the conversation's number and the error's
name. The conversation's memory is idle either way, and the next `OPEN` sets it to zero. The line goes the way of the stage's other
messages, so a paused reader holds up neither the stage nor its end, and gets the line once it goes on. The line needs
no memory. Conversations that fail together, with their connection, are counted in one line. The next request does not
meet the error.

An allocation that fails after admission is that request's `ERROR` `oom`; on stage 0 any allocation that fails while an
answer is made fails that answer with `oom`, the tokens it had included. A stage that runs out of memory while it stores a
prefix empties its reuse store. Ending a link, a session or a filled store allocates nothing. Any message
whose handling fails on stage 1 ends that conversation with `ERROR`, never the stage; on the link, handing a message
to the stage allocates nothing (its credit is accounted in the entry its frames made), a send that cannot allocate
queues and charges nothing (`oom`), and an allocation that fails on the I/O thread ends the connection, not the
process: its DOWN (`oom`) reaches the stage even when it cannot be queued, so the connection's conversations are
freed. A logit row with a non-finite value fails the answer
instead of picking. Every answer line names its run (the binary, checkpoint, cut, stop set, chunk, max_new and the
prompt ids' sha256); a run resumes only into an `--out` of the same run and a prompt whose render differs from the
reference's hash is refused, both before the model loads (exit 5).

With shared stage cuts, the launcher probes each box with its own full stage command plus
`--preflight-only`. Both commands must exit 0 before either stage starts. A refusal exits 75
and identifies the local memory limit. Each stage checks again at load time because the first
readings do not reserve memory. The SSH pair runner implements this ordering. The Windows setup
and service startup in tracker #208 and #547 must apply it on startup and restart, using the
service's execution context for each probe so that process limits match. Their integration test
must refuse each side in turn and observe zero loads on both boxes.

Context reuse (`--reuse-mb N` on both stages, `src/advisor/reuse.hpp`): each stage keeps the cache and state of
prompt prefixes it computed, on a grid of 8,192 tokens, in N MiB taken at load. Stage 0's `OPEN` then carries
`RESUME`, `step` = the largest grid point it holds for the prompt, and JSON `{"prompt_tokens", "reuse": {"stride",
"have": [grid points, largest first], "tokens": [the prompt's ids]}}`; stage 1 resumes from the largest point in
`have` it also holds and answers an empty `ACK` at it (0: none); both run from there. A box that evicted or
restarted holds less and the pair resumes from what both hold, or from 0. A restore that fails costs a full read, not
the answer: stage 1 opens the conversation again and answers `ACK` 0 (`ERROR` `oom` if no memory is left for it, as at
the first opening); stage 0, whose peer already stands at the point,
sends `CANCEL` and a new `OPEN` (a new session number) with `RESUME`, `step` 0 and an empty `have`. The flag alone asks for reuse: an `OPEN`
without it is the plain exchange, its payload read only for drafts (section 2) and not answered. Every stage 1, with a
store or without one, answers a flagged `OPEN` by `ERROR`, opening nothing, unless its JSON is exactly the offer: these
members, each once and no others at either level, only JSON whitespace after it, every number a JSON unsigned integer (no
fraction, no sign; ids and points within 32 bits), `prompt_tokens` 1 to the receiver's context (`context_limit` above
it), a stride above 0 (with a store, its own), `prompt_tokens` ids, at most `prompt_tokens / stride` points on the grid
below `prompt_tokens`, largest first, and `step` equal to the first point (0 when none). A stage without a store answers
such an `OPEN` by `ACK` 0.

A conversation with drafts resumes too. Its offer also carries `"draft":K,"context":C` (both or neither, K 1 to 64, C at
least 1) beside `prompt_tokens`, and every id is below the vocabulary; the passes above judge it in their order, so a bad
id in a prompt over the context is `protocol`, a K too large in one is `context_limit`, and a K too large with no free
place is `unsupported`. Stage 1 then reads the prompt's ids for its draft layer from the offer's `tokens`, whether it
resumes, holds nothing or has no store. For a point at n it also stores the draft layer's cache, row p under position
p + 4 (the row reads the token at p + 1, so under p it could serve another prompt), and the final hidden rows n-4 to n-1;
a restore copies the rows 0 to n-5 and runs the draft layer over the last four with the new prompt's tokens. `ACK` n goes
out only after all of it, the device's error check included. Stage 1 stores a point only if the draft layer has read the
prompt up to it: a conversation without drafts resumes from the points a drafting stage 1 holds but stores none there, so
the first conversation with drafts after it reads the prompt from its last drafted point, or from 0. Out of memory while
storing ends that answer with `oom` and empties that box's store.
None of a reused prompt's chunks crosses a multiple of stage 1's chunk or runs past `prompt_tokens` (`ERROR` protocol
otherwise), so every point is the end of a chunk. A chunk may be shorter: the state after a prefix does not depend on the
chunks it was read in.
The manifest names reuse and the chunk (`reuse 8192 chunk 2048`), so stages that differ in either do not pair.

## 8. The direct cable of two DGX Sparks (`src/link/cable.hpp`)

`LinkConfig::cable` gives the link a card (`verbs_card(ADDR)`, ADDR this box's address on the cable). Then the bytes of
`ROWS` go by RDMA from one link's memory into the other's, and every header, token, credit and `PING` stays in TLS. So
the order, the receive check and the liveness of sections 2 to 4 hold unchanged. Without it nothing here happens.

**What is not encrypted, and why.** The `ROWS` bytes on the cable are neither encrypted nor signed: the card moves them
past the processor, and nothing in the link would notice that somebody read or changed them on the way. That the cable
joins the two boxes directly is all that protects them, so whoever sets `cable` must have shown that it does; the link
cannot see a switch. It asks for a hop limit of 1, so no router carries a packet on. Who the other end is, is proven by
TLS: it gets a queue number, an address and a key only after its pinned key was checked, over that connection. No socket
is opened for it.

**The agreement.** `HELLO` and `HELLO_ACK` carry `"cable":1` from an end that has a card configured; a stage without one
ignores the member and is sent no `CABLE` frame, so the wire version stays 1. When both named it, the ends open their
cards, which is when libibverbs is loaded. The link already works meanwhile, over TLS. What a `CABLE` frame says is in `rows`:

| `rows` | from | payload | |
|---|---|---|---|
| 1 `OFFER` | dialer | 40 bytes: queue, first packet, packet size, key (`u32` each), address `u64`, port GID | its card is open |
| 2 `ACCEPT` | listener | the same of its own | it has joined the offer and takes writes |
| 3 `GO` | dialer | | it has joined too; from here on both may write |
| 4 `REFUSE` | either | the reason in words | no cable on this connection: both close what they opened |
| 5 `TAKEN` | either | | `step`: how many slots it has read on this connection |

The dialer alone has a clock: after `cable_wait` (5 s) it refuses. The listener writes only after `GO`, so a dialer that
refuses can close its memory at once. An `OFFER`, `ACCEPT` or `REFUSE` that crosses a refusal is dropped; any other frame
out of turn ends the connection.

**The bytes.** Each end has 16 slots of one fragment for what goes out and 16 for what comes in (4 MiB each way, 8 MiB of
locked memory and the card's queues, host memory: a DGX Spark has no GPUDirect RDMA). Only the second range is open to
the other end, for writing. A fragment of `ROWS` is written into the next slot with its frame number, and its header goes
over TLS with the flag `CABLE`. The receiver handles the frame once both are there and the numbers and sizes agree; the
frames after it wait meanwhile. A slot is used again when the receiver has reported it read and the card has reported it
sent. While none is free `ROWS` wait and other messages go on. So up to 4 MiB are past the order of section 3, 0.3 ms at
100 Gbit/s.

**What ends it.** The keys end with the connection, also when it was ended for another reason; the next connection
agrees anew with new ones. One key can last longer, the dialer's as well as the listener's: when the connection ends
while that end's card is still being opened or looks up the other end's address. It ends when that work returns, because
the queue and its memory cannot be taken from under the call. It opens only that connection's own slots, which nobody
reads any more. More writes unread than there are slots end the connection as a protocol error: a slot is written again
only after it was reported read, so no honest end does that, and what arrives without a frame never holds more than the
slots. A write that the card reports failed (a pulled cable: within about 2 s), or bytes that have not followed their
header after `dead_after`, end the connection: the running answers fail once with `advisor_peer_lost`, as on any lost
connection. That link does not use the cable again: each later connection starts with a `REFUSE` that names the failure,
and the rows go over TLS until the stage is started again. A lost peer is not always told from a lost cable, so a box
that lost its power can have the same effect.

**What the engine offers setup, the status line and the unit.** `LinkStats::cable` is `kOff`, `kAgreeing` or `kInUse`,
`cable_why` the reason while it is not in use, in words, at both ends; `cable_bytes_sent` and `cable_bytes_received` count
what really went over it. `ragon-link-probe --cable ADDR` on both sides is the check of section 6 over the cable. The
account needs to open `/dev/infiniband/uverbs*` and a limit on locked memory above 8 MiB, the default of a systemd unit:
16 MiB (`LimitMEMLOCK=16M`) hold the slots and the queues. Root is not needed. A build without `infiniband/verbs.h`
(Ubuntu's `libibverbs-dev`), a box without `libibverbs.so.1` and every other system have the whole link, on TLS.
