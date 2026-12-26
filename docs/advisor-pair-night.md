# The advisor pair's first whole answer on two Windows boxes

`scripts/advisor_pair_night.py` runs the whole chain from one controlling host: the cable, the product's own setup, one whole answer compared with a DGX Spark's, speed, memory, a half that is lost in the middle of an answer, and the removal. `scripts/advisor_pair_judge.py` applies the rules below to its records. `scripts/advisor_pair_box.py` is what a box does itself, and how it comes back when nobody asks it to any more. Each half alone passes its own check first ([one half alone](advisor-packed-windows.md#one-half-alone)).

This is one answer. It says that the chain works, not how good the advisor is: that takes the 120 answers of the full gate.

## The rules

| Rule | Holds when |
| --- | --- |
| halves | The check of each half alone ended with one verdict, `PASS`, and it is the file that the kit names by its SHA-256. |
| wire | Both boxes reach each other over a cable (`802.3`): the way to the other box goes over this adapter, and the probe's own bytes went through it. Name and rate are recorded. |
| link | The probe says `good` or `usable`, nothing is lost, and every reading is there with its full count: goodput in 4 MiB pieces, round trip idle and loaded, 200 steps of one and of four rows (p50 and p99), five new connections after a cut. |
| switch | With `advisor_windows_pair` off, setup refuses on both boxes and changes nothing. |
| setup | The first command ends at the other box's missing key, the next two succeed. Both boxes have the given pack and the engine program that the kit names by its SHA-256, as set up and as it lies there. |
| health | `ragon-admin advisor status` ends with 0 on both boxes and says that each half is ready and connected to the other. |
| prompt | The boxes were asked the reference's own tokens (SHA-256). |
| answer | The engine that answers ends with 0, and the answer ends by itself. Every token of the reference answer is compared: the pair picks the same one, or the reference itself had the next token within 3.752 of its pick. |
| repeat | The same question gets the same tokens and digests twice. |
| speed | The two runs are within 10 %. Tokens per second and the link's part of a token are recorded; there is no minimum. |
| memory | With its half loaded each box still has 12,288 MiB dedicated and 10,240 MiB host and commit memory free, in its own half's reading. |
| lost | The back half's program is ended while a question runs, and is gone. The question gets 503 within 90 seconds of that, and `status` says within 30 more that sessions can continue without advice. |
| continue | A session's hook ends with 0 and shows “The advisor did not answer. Continuing without advice.” |
| recovery | Only the back half is started again. `status` says on both boxes that the halves are ready and connected, so the word of the service is that of its new start, and the same question gets the same text as before the loss. |
| removed | `remove` succeeds, and both boxes are as before the first command: settings byte for byte, service, firewall, programs and the night's own scheduled task included. A session asks nobody. The model, two empty lock files and a record that says that nothing is set up stay by design. |
| blocks | Each block did its work, gave the locks of both boxes back, and held them no longer than its own minutes in the table below. |

Each rule ends as `PASS`, `FAIL`, or `OPEN` when the records do not say. A command that did not end with a whole number, such as one that ran out of time, is `OPEN`; one that failed is `FAIL`. The night is `PASS` only when all 16 are, and all records name the same night. Beside the verdict stand the digests of the kit, the program, the probe, the pack, the reference and the two halves' verdicts.

A seventeenth line, `cable`, says whether the cable limits the pair: for a token (one row of 32,768 bytes and its answer) and for 16 MiB of a prompt (512 rows), the cable's time beside the pair's own time for the same. It limits the pair when it takes half of that time or more. Whether it does is a result and no rule; without both numbers the night is `OPEN`.

3.752 is the largest gap at which two engines on the same Spark first parted in one of 385 answers. Where the pair picks another token that is allowed, the comparison goes on from the reference's token, so one early near tie does not end it. In 60 % of the places the reference allows no other token.

## Before the night

1. Both halves have passed alone, and their packs are in `advisor/model` of the profile that runs the setup. Setup checks them and downloads nothing. Without them it downloads 204 GB on each box and does not fit in a night's block.
2. Both boxes have a node with `ragon-advisor-packed.exe` of the same build, are paired with each other, and have a fixed page file and 96 GiB dedicated memory, as the inventory asks.
3. The owner has allowed two inbound firewall rules on the back box: one for the link probe's port, which the owner opens and closes, and `Ragon-Advisor-Link` for port 7611, which setup opens and the removal closes.
4. The logins that the controlling host uses are administrators. Each box has Python 3.11 or newer and `ssh-keygen`.
5. The kit's settings are filled in, in a file outside the repository, because it names the boxes:

```json
{"label": "JOB", "pin": "SHA-256 of the pack's manifest", "engine_sha256": "SHA-256 of ragon-advisor-packed.exe",
 "probe_sha256": "SHA-256 of ragon-link-probe.exe", "probe_port": 47611,
 "front": {
  "reach": ["ssh", "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=30", "FRONT"], "python": ["C:\\...\\python.exe"],
  "peer": "the back box's name as paired", "address": "the front box's address on the cable",
  "advisor": ["C:\\...\\ragon-admin.exe", "advisor"],
  "hook": ["C:\\Program Files\\Ragon\\current\\bin\\ragon.exe", "advise", "--hook", "PostToolUse"],
  "verdict": "verdict.txt of the front half's own check, seen from the kit's folder", "verdict_sha256": "its SHA-256",
  "paths": {"separator": "\\", "state": "C:\\Users\\...\\.local\\share\\dreamference\\advisor", "machine": "C:\\Windows\\RagonAdvisor",
   "work": "C:\\work\\JOB", "engine": "C:\\Program Files\\Ragon\\current\\engine\\ragon-advisor-packed.exe", "probe": "C:\\...\\ragon-link-probe.exe",
   "settings": "C:\\Users\\...\\.config\\dreamference\\config.toml", "lock": "C:\\lane-lock\\FRONT"}},
 "back": {"the same for the back box": "with its own names"}}
```

A name that is missing, unknown, empty or still to fill is refused, so the settings cannot redirect a part of the night. The paths with spaces need no quotes, because nothing passes through a shell on the box.

6. The owner has allowed the scheduled task `Ragon-Pair-Night` on both boxes. It runs each minute as the login's own account with highest rights, also with nobody signed in, and is gone after the night.

`python3 scripts/advisor_pair_night.py KIT - check` checks the settings and asks no box.

## The night

`python3 scripts/advisor_pair_night.py KIT RECORDS all` looks at both boxes first and changes nothing. It refuses to start when RECORDS is not empty, when the programs are not the kit's, when `work` is there already, or when a box has a pair, its firewall rule, its files or a running half. When another job has a box it ends with 75. The first file in RECORDS belongs to one night: a second start with the same RECORDS is refused and changes nothing of the first.

Then each box gets its record of the night and its guard, five blocks run with two minutes between them, and the judge follows. Each block takes both boxes' locks, and gives them back only when the pair has stopped. After `link` its four rules must hold, or no half is loaded.

| Block | What runs | At most |
| --- | --- | --- |
| `link` | Setup with the switch off, the probe. No GPU. | 15 min |
| `setup` | The three setup commands, status on both | 55 min |
| `answer` | The back half as a service, the front half by hand: the reference's question twice, then the comparison | 40 min |
| `loss` | Both as services: a question, the same one with the back half ended after 8 seconds, status, a session, the back half again | 55 min |
| `remove` | `remove` on both, a session | 10 min |

That is at most 3 hours and 3 minutes with the pauses. The times are limits, not measurements: no packed half has been loaded on these boxes yet. The removal does not wait for a job that took a box in a pause: the pair is stopped by then, and a removal needs no GPU. The records then say that this box's lock was another's, and that is no miss.

Exit codes: 0 every rule holds, 1 a rule is broken, the night was broken off or it was refused, 2 the records do not say, 75 a box is taken and nothing was started.

## How a box comes back

A box brings itself back; the controlling host only asks for it earlier. `hold.json` in the night's folder on the box says whose night it is, what was there before, and when the controlling host was last heard of. The controlling host says each minute that it is there. The scheduled task looks each minute, and after a restart: when nothing was heard for five minutes, or the night's 200 minutes are up, it begins the way back. The way back has eight minutes over all its attempts, the waits between them included. So at most 15 minutes after the controlling host went away a box is as before, or says that it is stuck. Time in which the box itself was off comes on top.

The way back ends the night's own commands, asks the product to stop and to remove the pair when a setup had begun, and puts back the settings. It then compares the box with its record from before, and only when nothing of the pair is left gives the lock back. A box that cannot come back keeps its lock and says `stuck`.

Only what is proved to be the night's own is ended, removed or given back:

- A process, by its id and the time that the system made it. An id alone is given again.
- The pair, by the id that setup gives it. The night writes down the ids of its own setups. A setup that was cut off left none: it counts as the night's while the box's lock names this night.
- A program of the pair, when the night's own service began it.
- The lock, when it names this night.
- The scheduled task, when it runs the program in this night's folder. When it cannot be started it is taken away again; when that fails too, the folder stays, so that the task has its program and ends the night by itself.
- The settings, when they are what the night last wrote. It looks before each write, also when it sets the switch a second time.

What is proved to be somebody else's goes on, does not hold the lock, and is named, so the night does not pass. What cannot be proved while the lock is still the night's keeps the lock and ends as `stuck`.

- `trial` instead of `all` shows this on the real boxes without a GPU: it runs the block `link`, goes silent, and looks whether both boxes come back alone. The rules halves, wire, link, switch and blocks judge it. At most 35 minutes.
- `remove` brings both boxes back now, for a person who comes back after the controlling host went away, or after `stuck`.

## What this does not show

- A box that goes silent without closing its connections, such as a pulled cable. The night ends the program, so the link closes at once.
- An answer in the product's own way that is compared token by token: the product's address gives text, so the comparison asks the engine itself, over the same service on the back box.
- The setup's own download and conversion.

## Stand-in boxes

`tests/tools/advisor_pair_standin.py` runs the same program on two stand-in boxes of one Linux machine, once as it should be, once with each of 17 faults, each of which must fail exactly one rule, and once with each of three things that must keep it from starting. Sixteen more nights are cut: in the setup, the answer, the loss and the removal the controlling host is killed, a connection is lost, a box restarts, or the time is up. Each box must then be as before by itself. The stand-in's service manager knows its process by itself, by id and time, and never from what the service wrote. A last check gives the product's `status` starts as Windows names them, an id with a time of its own, and must also find each of three ways to read them wrongly. Its first lines say what is real there. It builds `tests/tools/advisor_pair_standin.rs` against the product's crates, so it needs a checkout of the product repository and is not part of `ctest`. `tests/tools/test_advisor_pair_night.py` tests the rules alone, and `tests/tools/test_advisor_pair_recovery.py` the start, the cuts and the way back on two small boxes (`tests/tools/pair_boxes.py`); both are.

The parts that call Windows itself, such as the scheduled task, the adapter and the firewall rules, have not run on Windows yet. `trial` is their first run.
