# The advisor pair's first whole answer on two Windows boxes

`scripts/advisor_pair_night.py` runs the whole chain from one controlling host: the cable, the product's own setup, one whole answer compared with a DGX Spark's, speed, memory, a half that is lost in the middle of an answer, and the removal. `scripts/advisor_pair_judge.py` applies the rules below to its records. Each half alone passes its own check first ([one half alone](advisor-packed-windows.md#one-half-alone)).

This is one answer. It says that the chain works, not how good the advisor is: that takes the 120 answers of the full gate.

## The rules

| Rule | Holds when |
| --- | --- |
| halves | The check of each half alone ended with `PASS`. |
| wire | Both boxes reach each other over a cable (`802.3`). Name and rate are recorded. |
| link | The probe says `good` or `usable`, nothing is lost, and every reading is there: goodput in 4 MiB pieces, round trip idle and loaded, a step of one and of four rows (p50 and p99), a new connection after a cut. |
| switch | With `advisor_windows_pair` off, setup refuses on both boxes and changes nothing. |
| setup | The first command ends at the other box's missing key, the next two succeed. Both boxes have the given pack and the same engine program. |
| health | `ragon-admin advisor status` ends with 0 on both boxes and says that each half is ready and connected to the other. |
| prompt | The boxes were asked the reference's own tokens (SHA-256). |
| answer | The answer ends by itself. Every token of the reference answer is compared: the pair picks the same one, or the reference itself had the next token within 3.752 of its pick. |
| repeat | The same question gets the same tokens and digests twice. |
| speed | The two runs are within 10 %. Tokens per second and the link's part of a token are recorded; there is no minimum. |
| memory | With its half loaded each box still has 12,288 MiB dedicated and 10,240 MiB host and commit memory free. |
| lost | The back half's program ends while a question runs. The question gets 503 within 90 seconds, and within 30 more `status` says that sessions can continue without advice. |
| continue | A session's hook ends with 0 and shows “The advisor did not answer. Continuing without advice.” |
| recovery | Only the back half is started again. The front finds it, and the same question gets the same text as before the loss. |
| removed | Both boxes are as before the first command, settings, service, firewall and programs included, and a session asks nobody. The model, two empty lock files and a record that says that nothing is set up stay by design. |
| blocks | No block held the boxes for more than 60 minutes. |

3.752 is the largest gap at which two engines on the same Spark first parted in one of 385 answers. Where the pair picks another token that is allowed, the comparison goes on from the reference's token, so one early near tie does not end it. In 60 % of the places the reference allows no other token.

## Before the night

1. Both halves have passed alone, and their packs are in `advisor/model` of the profile that runs the setup. Setup checks them and downloads nothing. Without them it downloads 204 GB on each box and does not fit in a night's block.
2. Both boxes have a node with `ragon-advisor-packed.exe` of the same build, are paired with each other, and have a fixed page file and 96 GiB dedicated memory, as the inventory asks.
3. The owner has allowed two inbound firewall rules on the back box: one for the link probe's port, which the owner opens and closes, and `Ragon-Advisor-Link` for port 7611, which setup opens and the removal closes.
4. The logins that the controlling host uses are administrators. Each box has Python 3.11 or newer and `ssh-keygen`.
5. The kit's settings are filled in, in a file outside the repository, because it names the boxes:

```json
{"label": "JOB", "pin": "SHA-256 of the pack's manifest", "probe_port": 47611,
 "front": {
  "reach": ["ssh", "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=30", "FRONT"], "python": ["python"],
  "peer": "the back box's name as paired", "address": "the front box's address on the cable",
  "advisor": ["C:\\...\\ragon-admin.exe", "advisor"], "env": {},
  "hook": ["C:\\Program Files\\Ragon\\current\\bin\\ragon.exe", "advise", "--hook", "PostToolUse"], "hook_env": {},
  "verdict": "verdict.txt of the front half's own check, on the controlling host",
  "paths": {"separator": "\\", "state": "C:\\Users\\...\\.local\\share\\dreamference\\advisor", "machine": "C:\\Windows\\RagonAdvisor",
   "work": "C:\\work\\JOB", "engine": "C:\\Program Files\\Ragon\\current\\engine\\ragon-advisor-packed.exe", "probe": "C:\\...\\ragon-link-probe.exe",
   "settings": "C:\\Users\\...\\.config\\dreamference\\config.toml", "lock": "C:\\lane-lock\\FRONT"}},
 "back": {"the same for the back box": "with its own names"}}
```

`work` must not exist yet: the last block deletes it. The paths with spaces need no quotes, because nothing passes through a shell on the box.

## The night

`python3 scripts/advisor_pair_night.py KIT RECORDS all` runs the five blocks with two minutes between them, and then the judge. Each block takes both boxes' locks, and stops the pair before it gives them back.

| Block | What runs | At most |
| --- | --- | --- |
| `link` | The state of both boxes, setup with the switch off, the probe. No GPU. | 15 min |
| `setup` | The three setup commands, status on both | 55 min |
| `answer` | The back half as a service, the front half by hand: the reference's question twice, then the comparison | 40 min |
| `loss` | Both as services: a question, the same one with the back half ended after 8 seconds, status, a session, the back half again | 55 min |
| `remove` | `remove` on both, a session, the comparison with the state before | 10 min |

That is at most 3 hours and 3 minutes with the pauses. The times are limits, not measurements: no packed half has been loaded on these boxes yet. A block can also be run alone by its name, for example after exit code 75, which says that a box is taken and nothing was started.

Exit code 0 means that every rule holds. When a block breaks off, the next ones do not start, but the pair is removed. A connection that hangs is cut when the block's time is up; a box that cannot be reached then keeps its lock, and the output says `NOT GIVEN BACK`. When the controlling host itself goes away, run `remove` by hand; it also gives back the settings.

## What this does not show

- A box that goes silent without closing its connections, such as a pulled cable. The night ends the program, so the link closes at once.
- An answer in the product's own way that is compared token by token: the product's address gives text, so the comparison asks the engine itself, over the same service on the back box.
- The setup's own download and conversion.

## Stand-in boxes

`tests/tools/advisor_pair_standin.py` runs the same program on two stand-in boxes of one Linux machine, once as it should be and once with each of 16 faults, each of which must fail exactly one rule. Its first lines say what is real there. It builds `tests/tools/advisor_pair_standin.rs` against the product's crates, so it needs a checkout of the product repository and is not part of `ctest`. `tests/tools/test_advisor_pair_night.py` tests the rules alone and is.
