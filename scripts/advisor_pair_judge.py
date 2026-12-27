"""The pass rules of the advisor pair's night (docs/advisor-pair-night.md), and the judge that applies them.

advisor_pair_judge.py RECORDS    one line per rule, the cable, and the verdict: PASS (exit 0), FAIL (1) or OPEN (2)

It reads the records of advisor_pair_night.py and nothing else. A rule that is broken fails. A rule whose records are missing,
incomplete, or not of this night does not hold either: without a broken rule beside it the verdict is then OPEN, never PASS.
"""

import hashlib
import json
import math
import re
import sys
from pathlib import Path

REFERENCE = Path(__file__).resolve().parent.parent / "tests" / "glm53" / "ref" / "pair_night_reference.json"
# The most that the reference put between its pick and the next token where two engines on the same machine first parted
# in one of 385 answers. A pick may differ from the reference only where the reference's own gap is no larger.
GAP = 3.752
DEDICATED_MB, HOST_MB = 12 * 1024, 10 * 1024  # still free on a box that holds its half and has answered
MINUTES = {"link": 15, "setup": 55, "answer": 40, "loss": 55, "remove": 10}  # what a block may hold a box's lock
SPREAD = 0.10  # two runs of one answer
SAID_WITHIN_S = 90  # as long as a session waits for the advisor
STATUS_WITHIN_S = 30  # and then `status` has said it too
NOTICE = "The advisor did not answer. Continuing without advice."
WITHOUT = "Sessions can continue without advice."
HEALTHY = ("Stage 0 on this box: ready, and connected to the other half.", "Stage 1 on this box: ready, and connected to the other half.")
BOXES = ("front", "back")
# What the probe is asked for, and so what it must have counted. Round trips are timed each half second for five seconds.
PROBE = {"idle": 5, "seconds": 5, "steps": 200, "reconnects": 5}
COUNTS = {"step_1row": (200, 200), "step_4rows": (200, 200), "reconnect": (5, 5), "ping_idle": (5, 50), "ping_load": (5, 50)}
ROW = 4 * 4096 * 2  # four streams of 4,096 BF16
STEP_BYTES = ROW + 40 + 56  # a row with its header, and the answer to it
CHUNK_BYTES = 512 * ROW  # 16 MiB
AROUND = 4096  # what the encryption and TCP add to a step at most
LIMITS = 0.5  # the cable limits a step when it takes at least half of it: as long as both halves together
GATE = ("halves", "wire", "link", "switch")  # what must hold before a half is loaded
TRIAL = (*GATE, "blocks")  # what the trial has records for


class Missed(Exception):
    """Why a rule is broken."""


class Unknown(Exception):
    """Why the records do not say whether a rule holds."""


def need(holds, why):
    if not holds:
        raise Missed(why)


def known(holds, why):
    if not holds:
        raise Unknown(why)


def loads(text):
    """JSON in which each name is there once and each number is one."""

    def once(pairs):
        found = dict(pairs)
        if len(found) != len(pairs):
            raise ValueError(f"a name is there twice: {sorted(name for name, _ in pairs)}")
        return found

    def never(name):
        raise ValueError(f"{name} is no reading")

    return json.loads(text, object_pairs_hook=once, parse_constant=never)


def number(value, what, least=0.0, *, above=False, whole=False):
    """The value, if it is a reading: a finite number that is not too small to be one."""
    kind = int if whole else (int, float)
    known(isinstance(value, kind) and not isinstance(value, bool) and math.isfinite(value) and (value > least if above else value >= least),
          f"{what} is no reading: {value!r}")  # fmt: skip
    return value


def tokens(value, what):
    known(isinstance(value, list) and value and all(isinstance(t, int) and not isinstance(t, bool) and t >= 0 for t in value), f"{what}: no list of tokens")
    return value


def digest(value, what):
    known(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value), f"{what} is no SHA-256: {value!r}")
    return value


def ended(done, what):
    """How a command ended. A truth value is no exit code, though Python counts False as 0."""
    known(isinstance(done, dict) and type(done.get("exit")) is int, f"{what}: it has no end")
    return done["exit"]


def command(done, what):
    """A command that came to its end on the box, within a time that was taken."""
    ended(done, what)
    known(isinstance(done["out"], str), f"{what}: what it said was not read")
    number(done["seconds"], f"{what}: its time")
    return done


def sha(value):
    return hashlib.sha256(json.dumps(value).encode()).hexdigest()


def identity(r):
    """What the night was run with, checked before its start, in full."""
    kit = r["kit"]
    return {name: digest(kit[name], name) for name in ("kit", "engine", "probe", "pin", "reference", "front half", "back half")}


def passed(stage, text):
    """Whether this is the verdict of a half that passed alone: one verdict, not a pass with a later miss under it."""
    return [line.strip() for line in text.splitlines() if "VERDICT" in line] == [f"VERDICT stage {stage}: PASS, 14 rules"]


def halves(r):
    ids = identity(r)
    for n, box in enumerate(BOXES):
        text = r["halves"][box]
        need(passed(n, text), f"the {box} half alone has not passed its own check")
        known(hashlib.sha256(text.encode()).hexdigest() == ids[f"{box} half"], f"the {box} half's verdict is not the one that the night was started with")
    return "both halves passed alone"


def probed(r):
    """The probe's own reading, with every number that #207 asks for."""
    got = loads(command(r["link"], "the probe")["out"])
    for name, (least, most) in COUNTS.items():
        n = number(got[name]["n"], f"{name}: its count", whole=True)
        known(least <= n <= most, f"{name} was measured {n} times, not {least} to {most}")
        half, late = (number(got[name][p], f"{name} {p}", above=True) for p in ("p50_ms", "p99_ms"))
        known(half <= late, f"{name}: half of them took up to {half} ms, but 99 % up to {late}")
    number(got["goodput_MBps"], "the goodput", above=True)
    sent = number(got["step_1row"]["wire_bytes"], "the bytes of a step", whole=True)
    known(STEP_BYTES <= sent <= STEP_BYTES + AROUND, f"a step had {sent} bytes on the cable, not {STEP_BYTES} and what goes around them")
    return got


def link(r):
    done = command(r["link"], "the probe")
    need(done["exit"] == 0 or '"verdict"' in done["out"], f"the probe ended with {done['exit']}: {done['out'][-300:]}")
    got = probed(r)
    need(done["exit"] == 0 and got["verdict"] in ("good", "usable") and got["lost"] is None, f"the link is {got['verdict']}: {got['reason']}")
    ms = {name: (got[name]["p50_ms"], got[name]["p99_ms"]) for name in COUNTS}
    return (f"{got['goodput_MBps']:.0f} MB/s; round trip idle {ms['ping_idle'][0]:.2f}, loaded {ms['ping_load'][0]:.2f} ms; one row {ms['step_1row'][0]:.2f}/"
            f"{ms['step_1row'][1]:.2f}, four rows {ms['step_4rows'][0]:.2f}/{ms['step_4rows'][1]:.2f} ms (p50/p99); again after a cut in {ms['reconnect'][0]:.0f} ms")  # fmt: skip


def wire(r):
    """Both ends are a cable, and the probe's own bytes went through these two adapters."""
    sent, said = 0.9 * 1e6 * probed(r)["goodput_MBps"] * PROBE["seconds"], []
    for box, way in zip(BOXES, ("sent", "received"), strict=True):
        before, after = r["interface"][box]["before"], r["interface"][box]["after"]
        name = after["Name"]
        need(after["medium"] == "802.3" and number(after["bps"], "the rate", whole=True) > 0, f"{box}: {name} is {after['medium']} at {after['bps']} bit/s, not a cable")
        known(isinstance(name, str) and name and before["Name"] == name, f"{box}: the adapter was {before['Name']!r} and then {name!r}")
        need(after["route"] == name, f"{box}: the way to the other box goes over {after['route']!r}, not over {name}")
        through = number(after[way], f"{box}: bytes", whole=True) - number(before[way], f"{box}: bytes", whole=True)
        need(through >= sent, f"{box}: only {through / 1e6:.0f} MB went through {name}; the probe moved {sent / 1e6:.0f} MB or more")
        said.append(f"{box} {name} {after['bps'] / 1e9:g} Gbit/s, {through / 1e6:.0f} MB {way}")
    return ", ".join(said)


def state_of(record, what):
    """One reading of all that a setup changes on a box."""
    known(isinstance(record, dict) and set(record) == {"state", "machine", "work", "settings", "system", "guard"}, f"{what}: the reading is not whole")
    known(all(isinstance(record[name], list) for name in ("state", "machine", "work")), f"{what}: the folders were not read")
    known(record["settings"] is None or digest(record["settings"], f"{what}: settings"), f"{what}: the settings were not read")
    system = record["system"]
    known(set(system) == {"service", "rules", "programs"} and isinstance(system["rules"], list), f"{what}: the system was not read")
    for name, value in (("service", system["service"]), ("programs", system["programs"]), ("guard", record["guard"])):
        number(value, f"{what}: {name}", whole=True)
    return record


def switch(r):
    off = r["switch off"]
    for box in BOXES:
        done = off[box]
        said = command(done["setup"], f"{box}: setup with the switch off")
        need(said["exit"] == 1 and "advisor_windows_pair" in said["out"], f"{box}: setup did not refuse with the switch off")
        # The night's own folder holds the kit's records, which go on changing; a setup has no business there.
        before, after = ({**state_of(done[when], box), "work": []} for when in ("before", "after"))
        need(before == after, f"{box}: a setup with the switch off changed the box")
    return "with the switch off setup refuses and changes nothing"


def setup(r):
    first, second, third = (command(r["setup"][n], n) for n in ("front first", "back", "front again"))
    need(first["exit"] == 1 and WITHOUT in first["out"], "the first setup did not end at the other box's missing key")
    for box, done in (("back", second), ("front", third)):
        need(done["exit"] == 0, f"{box}: setup ended with {done['exit']}: {done['out'][-300:]}")
    ids, stages = identity(r), [r["stage"][box] for box in BOXES]
    need(all(s["manifest"] == ids["pin"] for s in stages), "a box was set up with another pack")
    need(all(digest(s[name], name) == ids["engine"] for s in stages for name in ("build", "now")), "a box runs another engine program than the night was started with")
    return f"{first['seconds'] + second['seconds'] + third['seconds']:.0f} s in three commands; the same engine program on both boxes"


def health(r):
    for n, box in enumerate(BOXES):
        done = command(r["health"][box], f"{box}: status")
        need(done["exit"] == 0 and HEALTHY[n] in done["out"], f"{box}: status ended with {done['exit']}: {done['out'][-300:]}")
    return "both boxes say ready"


def reference(r):
    """The reference answer, which is the one that is shipped with the rules."""
    known(sha(r["reference"]) == identity(r)["reference"] == sha(loads(REFERENCE.read_text("utf-8"))), "the reference is not the one of these rules")
    return r["reference"]


def prompt(r):
    ref, job = reference(r), r["job"]
    need(sha(tokens(job["tokens"], "the question")) == ref["prompt_sha256"] and job["max_new"] == ref["max_new"], "the boxes were not asked what the reference was asked")
    return f"the reference's own {len(job['tokens'])} tokens"


def answers(r):
    got = r["answer"]["answers"]
    need(len(got) == 2 and all("ids" in a for a in got), f"not two answers: {[a.get('why', 'ids') for a in got]} {r['answer'].get('failed', '')}")
    known([a["id"] for a in got] == ["first", "second"], f"the two answers are to {[a['id'] for a in got]}")
    for a in got:
        ids = tokens(a["ids"], "an answer")
        known(len(ids) > 1 and len(a["digests"]) == len(ids) and all(isinstance(d, (int, str)) and d != "" for d in a["digests"]), "an answer has not one digest for each token")
        for name in ("prefill_ms", "decode_ms"):
            number(a[name], name, above=True)
    return got


def answer(r):
    """The first answer is whole, and nowhere in the reference answer does the pair pick a token that the rule forbids."""
    need(not r["answer"].get("failed"), f"the engine's driver failed: {r['answer'].get('failed')}")
    code = ended(r["answer"], "the engine that answered")
    need(code == 0, f"the engine that answered ended with {code}")
    ref, first = reference(r), answers(r)[0]
    need(first["end"] == "stop", f"the answer ended with {first['end']}")
    near, reached = [], 0
    for run in [{"at": 0, "ids": first["ids"]}, *r["answer"]["rounds"]]:
        number(run["at"], "a round's place", whole=True)
        need(run["at"] <= reached, f"the tokens from {reached} to {run['at']} were not compared")
        at = run["at"]
        for pick in tokens(run["ids"], "a round"):
            if at == len(ref["ids"]):
                break
            if pick != ref["ids"][at]:
                gap = ref["gaps"][at]
                need(gap <= GAP, f"token {at} is {pick}, the reference has {ref['ids'][at]} with {gap:.2f} to the next one")
                near.append(at)
                at += 1
                break
            at += 1
        reached = max(reached, at)
    need(reached == len(ref["ids"]), f"only {reached} of {len(ref['ids'])} tokens of the reference were compared")
    others = sorted(set(near))
    return f"{len(first['ids'])} tokens, whole; {len(ref['ids']) - len(others)} of {len(ref['ids'])} reference tokens equal, near ties at {others}"


def repeat(r):
    first, second = answers(r)
    need(first["ids"] == second["ids"] and first["digests"] == second["digests"], "the same question got two answers")
    return "asked twice, the same answer"


def speed(r):
    got = answers(r)
    each = [a["decode_ms"] / (len(a["ids"]) - 1) for a in got]
    need(max(each) / min(each) <= 1 + SPREAD, f"{each[0]:.1f} and {each[1]:.1f} ms a token are further apart than 10 %")
    wired = probed(r)["step_1row"]["p50_ms"]
    return (f"{1000 / each[0]:.2f} and {1000 / each[1]:.2f} tokens/s, prompt {got[0]['prefill_ms']:.0f} ms; "
            f"the link has {wired:.2f} of {each[0]:.1f} ms a token ({100 * wired / each[0]:.0f} %)")  # fmt: skip


def cable(r):
    """#207: whether the cable limits the pair, for a token and for 16 MiB of a prompt, each beside the pair's own time for it.

    The pair sends a prompt in pieces of 32 rows. Its time for 512 rows is its time for the question's rows, all of which cross
    the cable, times 512 over their number.
    """
    wire(r)
    probe, got = probed(r), answers(r)
    parts = (
        (f"a token ({STEP_BYTES:,} bytes)", probe["step_1row"]["p50_ms"], min(a["decode_ms"] / (len(a["ids"]) - 1) for a in got)),
        (f"16 MiB of a prompt ({CHUNK_BYTES // ROW} rows)", CHUNK_BYTES / probe["goodput_MBps"] / 1e3, min(a["prefill_ms"] for a in got) * CHUNK_BYTES / ROW / len(r["job"]["tokens"])),
    )  # fmt: skip
    return "; ".join(f"{what}: {on:.2f} of {whole:.1f} ms are the cable ({100 * on / whole:.0f} %), {'which LIMITS it' if on >= LIMITS * whole else 'not the limit'}"
                     for what, on, whole in parts)  # fmt: skip


def memory(r):
    said = []
    for n, box in enumerate(BOXES):
        done = command(r["memory"][box], f"{box}: the inventory")
        need(done["exit"] == 0, f"{box}: no reading: {done['err'][-300:]}")
        got = loads(done["out"])
        known(got["stage"] == n, f"{box}: this is the reading of stage {got['stage']}")
        free = [number(got[name], f"{box}: {name}", whole=True) for name in ("dedicated_mb", "host_mb", "commit_mb")]
        need(free[0] >= DEDICATED_MB and min(free[1:]) >= HOST_MB, f"{box}: only {free[0]} MB dedicated, {free[1]} MB host, {free[2]} MB commit free")
        said.append(f"{box} {free[0]}/{free[1]}/{free[2]} MB")
    return "free dedicated/host/commit: " + ", ".join(said)


def lost(r):
    got, kill = r["lost"], r["lost"]["kill"]
    need(got["before"]["status"] == 200, f"no answer before the loss: {got['before']}")
    need(kill["killed"] == 1 and kill["gone"] is True, f"the back half was not ended: {kill}")
    number(kill["pid"], "the ended program's id", above=True, whole=True)
    sent, killed, acked, ended = (number(got[name], name) for name in ("sent_s", "killed_s", "acked_s", "ended_s"))
    known(sent < killed <= acked, f"the question was sent at {sent}, the end was asked for at {killed} and done at {acked}")
    need(got["open"] is True and killed < ended, "the answer had ended before the back half did")
    need(got["during"]["status"] == 503, f"the question got {got['during']['status']}: {got['during']['body'][:200]}")
    took = ended - killed
    need(took <= SAID_WITHIN_S, f"the front half said it only after {took:.0f} s")
    status = command(got["status"], "status after the loss")
    need(status["exit"] == 1 and WITHOUT in status["out"], f"status does not say it: {status['out'][-300:]}")
    need(number(got["status_s"], "the wait for status") <= STATUS_WITHIN_S and status["seconds"] <= STATUS_WITHIN_S, f"status said it only after {max(got['status_s'], status['seconds']):.0f} s")
    return f"the question ended {took:.1f} s after the loss: {loads(got['during']['body'])}"


def continues(r):
    done = command(r["hook lost"], "the hook")
    need(done["asked"] is True, "the session was handed no advisor")
    need(done["exit"] == 0, f"the hook ended with {done['exit']}, which stops the turn")
    need(done["out"].strip() and loads(done["out"]) == {"systemMessage": NOTICE}, f"the session shows: {done['out'][:300]!r}")
    return f"the session shows {NOTICE!r} and goes on"


def recovery(r):
    got = r["recovery"]
    need(command(got["start"], "start")["exit"] == 0, f"the lost half was not started: {got['start']['out'][-300:]}")
    for n, box in enumerate(BOXES):
        said = command(got[box], f"{box}: status after the restart")
        need(said["exit"] == 0 and HEALTHY[n] in said["out"], f"{box} did not come back: {said['out'][-300:]}")
    need(got["after"]["status"] == 200, f"no answer after the restart: {got['after']}")
    texts = [loads(a["body"])["choices"][0]["message"]["content"] for a in (r["lost"]["before"], got["after"])]
    need(texts[0] and texts[0] == texts[1], "the same question got another answer after the restart")
    return "only the lost half was started again, and the same question got the same answer"


def as_before(r):
    for box in BOXES:
        before, after = (state_of(r[when][box], f"{box} {when}") for when in ("before", "after"))
        left = [name for name in before if before[name] != after[name]]
        need(not left, f"{box}: not as before: {[(name, before[name], after[name]) for name in left]}")
        came = r["returned"][box]
        need(came["state"] == "returned" and came["left"] == [], f"{box}: it did not come back: {came}")


def removed(r):
    for box in BOXES:
        got = r["removed"][box]
        gone, status = command(got["remove"], f"{box}: remove"), command(got["status"], f"{box}: status")
        need(gone["exit"] == 0 and status["exit"] == 3, f"{box}: remove ended with {gone['exit']}, status with {status['exit']}")
    as_before(r)
    done = command(r["hook removed"], "the hook")
    need(done["exit"] == 0 and not done["out"].strip() and done["asked"] is False, f"a session is still told of the advisor: {done['out'][:300]!r}")
    return "both boxes are as before, and a session asks nobody"


def blocks(r):
    """Each block did its work, gave both locks back, and took no longer than it may."""
    took, wanted = r["blocks"], ("link",) if r["night"]["what"] == "trial" else tuple(MINUTES)
    for name, block in took.items():
        need(block.get("failed") is None, f"{name}: broken off: {block.get('failed')}")
        kept = [box for box, back in block.get("locks", {}).items() if back is False]
        need(not kept, f"{name}: no lock was given back on {' and '.join(kept)}: {block.get('why')}")
    known(set(took) == set(wanted), f"blocks: {sorted(took)}")
    for name, block in took.items():
        known("failed" in block, f"{name}: nothing says how it ended")
        fine = (True, "another's") if name == "remove" else (True,)  # the removal does not wait for a job that took a box in the pause
        known(set(block["locks"]) == set(BOXES) and all(type(back) in (bool, str) and back in fine for back in block["locks"].values()), f"{name}: the locks: {block['locks']}")
        number(block["minutes"], f"the time of {name}", above=True)
    over = {name: block["minutes"] for name, block in took.items() if block["minutes"] > MINUTES[name]}
    need(not over, f"a lock was held too long: {over} minutes")
    return ", ".join(f"{name} {block['minutes']:.1f}" for name, block in took.items()) + " minutes; every lock that was taken was given back"


RULES = {
    "halves": halves, "wire": wire, "link": link, "switch": switch, "setup": setup, "health": health, "prompt": prompt, "answer": answer,
    "repeat": repeat, "speed": speed, "memory": memory, "lost": lost, "continue": continues, "recovery": recovery, "removed": removed, "blocks": blocks,
}  # fmt: skip


def apply(rule, records):
    """Whether it holds, and what it saw. What does not hold is a miss, or open where the records do not say."""
    try:
        return True, rule(records)
    except Missed as missed:
        return False, str(missed)
    except Unknown as why:
        return False, f"open: {why}"
    except (KeyError, IndexError, TypeError, ValueError, AttributeError, ZeroDivisionError, OverflowError) as error:
        return False, f"open: no usable record: {type(error).__name__} {error}"


def judge(records, rules=tuple(RULES)):
    """Every rule's name with whether it holds and what it saw."""
    return {name: apply(RULES[name], records) for name in rules}


def verdict(said):
    """PASS when everything holds, FAIL when a rule is broken, and otherwise OPEN: the records do not say."""
    missed = [what for holds, what in said if not holds]
    return "PASS" if not missed else "OPEN" if all(what.startswith("open: ") for what in missed) else "FAIL"


def read(folder):
    """The records of one night: each says whose it is."""
    found = {path.stem: loads(path.read_text("utf-8")) for path in Path(folder).glob("*.json")}
    nights = {record["night"] for record in found.values()}
    if len(nights) != 1:
        raise ValueError(f"these are the records of {len(nights)} nights")
    return {name: record["record"] for name, record in found.items()}


def alone(r):
    """The trial: the controlling host went silent, and each box came back by itself."""
    as_before(r)
    for box in BOXES:
        need("not heard of" in r["returned"][box]["why"], f"{box}: it was brought back because {r['returned'][box]['why']}")
        need(number(r["alone"][box], "the time") <= r["night"]["return_s"], f"{box}: it took {r['alone'][box]:.0f} s")
    return "with the controlling host silent both boxes were as before after " + " and ".join(f"{r['alone'][box] / 60:.1f}" for box in BOXES) + " minutes"


def main(folder):
    try:
        records = read(folder)
        trial = records["night"]["what"] == "trial"
    except (OSError, KeyError, TypeError, ValueError) as error:
        print(f"VERDICT OPEN: no records of one night: {type(error).__name__} {error}")
        return 2
    said = judge(records, TRIAL if trial else tuple(RULES))
    said |= {"alone": apply(alone, records)} if trial else {"cable": apply(cable, records)}
    for name, (holds, what) in said.items():
        print("PASS" if holds else "OPEN" if what.startswith("open: ") else "FAIL", f"{name}: {what.removeprefix('open: ')}")
    with_what = records.get("kit", {})
    print("night", records["night"].get("id"), *(f"\n  {name} {value}" for name, value in with_what.items()))
    end = verdict(said.values())
    print(f"VERDICT {end}{' of the trial' if trial else ''}")
    return {"PASS": 0, "FAIL": 1, "OPEN": 2}[end]


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1]))
