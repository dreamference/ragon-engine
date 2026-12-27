"""The pass rules of the advisor pair's night (docs/advisor-pair-night.md), and the judge that applies them.

advisor_pair_judge.py RECORDS    one line per rule; exit 0 only when every rule holds

It reads the records of advisor_pair_night.py and nothing else. A rule whose records are missing fails.
"""

import hashlib
import json
import math
import sys
from pathlib import Path

# The most that the reference put between its pick and the next token where two engines on the same machine first parted
# in one of 385 answers. A pick may differ from the reference only where the reference's own gap is no larger.
GAP = 3.752
DEDICATED_MB, HOST_MB = 12 * 1024, 10 * 1024  # still free on a box that holds its half and has answered
BLOCK_MINUTES = 60  # a block holds a box's lock no longer
SPREAD = 0.10  # two runs of one answer
SAID_WITHIN_S = 90  # as long as a session waits for the advisor
NOTICE = "The advisor did not answer. Continuing without advice."
WITHOUT = "Sessions can continue without advice."
HEALTHY = ("Stage 0 on this box: ready, and connected to the other half.", "Stage 1 on this box: ready, and connected to the other half.")
BOXES = ("front", "back")


class Missed(Exception):
    """Why a rule does not hold."""


def need(holds, why):
    if not holds:
        raise Missed(why)


def halves(r):
    for n, box in enumerate(BOXES):
        need(f"VERDICT stage {n}: PASS" in r["halves"][box], f"the {box} half alone has not passed its own check")
    return "both halves passed alone"


def link(r):
    done = r["link"]
    need(done["exit"] == 0, f"the probe ended with {done['exit']}: {done['out'][-300:]}")
    got = json.loads(done["out"])
    times = [got[k][p] for k in ("ping_idle", "ping_load", "step_1row", "step_4rows", "reconnect") for p in ("p50_ms", "p99_ms")]
    need(all(isinstance(t, (int, float)) and math.isfinite(t) and t > 0 for t in [*times, got["goodput_MBps"]]), f"a reading is missing: {times}")
    need(got["verdict"] in ("good", "usable") and got["lost"] is None, f"the link is {got['verdict']}: {got['reason']}")
    return (f"{got['goodput_MBps']:.0f} MB/s; round trip idle {times[0]:.2f}, loaded {times[2]:.2f} ms; one row {times[4]:.2f}/{times[5]:.2f}, "
            f"four rows {times[6]:.2f}/{times[7]:.2f} ms (p50/p99); again after a cut in {times[8]:.0f} ms")  # fmt: skip


def wire(r):
    found = [r["interface"][box] for box in BOXES]
    for box, adapter in zip(BOXES, found, strict=True):
        need(adapter["medium"] == "802.3" and adapter["bps"] > 0, f"{box}: {adapter['Name']} is {adapter['medium']} at {adapter['bps']} bit/s, not a cable")
    return ", ".join(f"{box} {a['Name']} {a['bps'] / 1e9:g} Gbit/s" for box, a in zip(BOXES, found, strict=True))


def switch(r):
    off = r["switch off"]
    for box in BOXES:
        done = off[box]
        need(done["setup"]["exit"] == 1 and "advisor_windows_pair" in done["setup"]["out"], f"{box}: setup did not refuse with the switch off")
        need(done["before"] == done["after"], f"{box}: a setup with the switch off changed the box")
    return "with the switch off setup refuses and changes nothing"


def setup(r):
    first, second, third = (r["setup"][n] for n in ("front first", "back", "front again"))
    need(first["exit"] == 1 and WITHOUT in first["out"], "the first setup did not end at the other box's missing key")
    for box, done in (("back", second), ("front", third)):
        need(done["exit"] == 0, f"{box}: setup ended with {done['exit']}: {done['out'][-300:]}")
    stages = [r["stage"][box] for box in BOXES]
    need(all(s["manifest"] == r["kit"]["pin"] for s in stages), "a box was set up with another pack")
    need(stages[0]["build"] == stages[1]["build"], "the two boxes run different engine programs")
    return f"{first['seconds'] + second['seconds'] + third['seconds']:.0f} s in three commands; engine {stages[0]['build'][:12]}"


def health(r):
    for n, box in enumerate(BOXES):
        done = r["health"][box]
        need(done["exit"] == 0 and HEALTHY[n] in done["out"], f"{box}: status ended with {done['exit']}: {done['out'][-300:]}")
    return "both boxes say ready"


def sha(tokens):
    return hashlib.sha256(json.dumps(tokens).encode()).hexdigest()


def prompt(r):
    need(sha(r["job"]["tokens"]) == r["reference"]["prompt_sha256"], "the boxes were not asked what the reference was asked")
    return f"the reference's own {len(r['job']['tokens'])} tokens"


def answers(r):
    got = r["answer"]["answers"]
    need(len(got) == 2 and all("ids" in a for a in got), f"not two answers: {[a.get('why', 'ids') for a in got]} {r['answer'].get('failed', '')}")
    return got


def answer(r):
    """The first answer is whole, and nowhere in the reference answer does the pair pick a token that the rule forbids."""
    ref, first = r["reference"], answers(r)[0]
    need(first["end"] == "stop", f"the answer ended with {first['end']}")
    near, reached = [], 0
    for run in [{"at": 0, "ids": first["ids"]}, *r["answer"]["rounds"]]:
        need(run["at"] <= reached, f"the tokens from {reached} to {run['at']} were not compared")
        at = run["at"]
        for pick in run["ids"]:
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


def speeds(r):
    return [a["decode_ms"] / (len(a["ids"]) - 1) for a in answers(r)]


def speed(r):
    each = speeds(r)
    need(min(each) > 0 and max(each) / min(each) <= 1 + SPREAD, f"{each[0]:.1f} and {each[1]:.1f} ms a token are further apart than 10 %")
    wired = json.loads(r["link"]["out"])["ms_per_token"]["decode_p50"]
    return (f"{1000 / each[0]:.2f} and {1000 / each[1]:.2f} tokens/s, prompt {answers(r)[0]['prefill_ms']:.0f} ms; "
            f"the link has {wired:.2f} of {each[0]:.1f} ms a token ({100 * wired / each[0]:.0f} %)")  # fmt: skip


def memory(r):
    said = []
    for box in BOXES:
        done = r["memory"][box]
        need(done["exit"] == 0, f"{box}: no reading: {done['err'][-300:]}")
        got = json.loads(done["out"])
        free = got["dedicated_mb"], got["host_mb"], got["commit_mb"]
        need(free[0] >= DEDICATED_MB and min(free[1:]) >= HOST_MB, f"{box}: only {free[0]} MB dedicated, {free[1]} MB host, {free[2]} MB commit free")
        said.append(f"{box} {free[0]}/{free[1]}/{free[2]} MB")
    return "free dedicated/host/commit: " + ", ".join(said)


def lost(r):
    got = r["lost"]
    need(got["before"]["status"] == 200, f"no answer before the loss: {got['before']}")
    need(got["kill"]["killed"] == 1, f"the back half was not ended: {got['kill']}")
    need(got["asked_s"] < got["killed_s"] < got["ended_s"], "the answer had ended before the back half did")
    need(got["during"]["status"] == 503, f"the question got {got['during']['status']}: {got['during']['body'][:200]}")
    took = got["ended_s"] - got["killed_s"]
    need(took <= SAID_WITHIN_S, f"the front half said it only after {took:.0f} s")
    need(got["status"]["exit"] == 1 and WITHOUT in got["status"]["out"], f"status does not say it: {got['status']['out'][-300:]}")
    return f"the question ended {took:.1f} s after the loss: {json.loads(got['during']['body'])}"


def continues(r):
    done = r["hook lost"]
    need(done["asked"], "the session was handed no advisor")
    need(done["exit"] == 0, f"the hook ended with {done['exit']}, which stops the turn")
    need(done["out"].strip() and json.loads(done["out"]) == {"systemMessage": NOTICE}, f"the session shows: {done['out'][:300]!r}")
    return f"the session shows {NOTICE!r} and goes on"


def recovery(r):
    got = r["recovery"]
    need(got["start"]["exit"] == 0 and got["front"]["exit"] == 0, f"the pair did not come back: {got['front']['out'][-300:]}")
    need(got["after"]["status"] == 200, f"no answer after the restart: {got['after']}")
    texts = [json.loads(a["body"])["choices"][0]["message"]["content"] for a in (r["lost"]["before"], got["after"])]
    need(texts[0] and texts[0] == texts[1], "the same question got another answer after the restart")
    return "only the lost half was started again, and the same question got the same answer"


def removed(r):
    for box in BOXES:
        got = r["removed"][box]
        need(got["remove"]["exit"] == 0 and got["status"]["exit"] == 3, f"{box}: remove ended with {got['remove']['exit']}, status with {got['status']['exit']}")
        before, after = r["before"][box], r["after"][box]
        left = [name for name in before if before[name] != after.get(name)]
        need(not left, f"{box}: not as before: {[(name, before[name], after.get(name)) for name in left]}")
    done = r["hook removed"]
    need(done["exit"] == 0 and not done["out"].strip() and not done["asked"], f"a session is still told of the advisor: {done['out'][:300]!r}")
    return "both boxes are as before, and a session asks nobody"


def blocks(r):
    took = r["blocks"]
    need(set(took) == {"link", "setup", "answer", "loss", "remove"}, f"blocks: {sorted(took)}")
    over = {name: m for name, m in took.items() if m > BLOCK_MINUTES}
    need(not over, f"a lock was held too long: {over} minutes")
    return ", ".join(f"{name} {m:.1f}" for name, m in took.items()) + " minutes"


RULES = {
    "halves": halves, "wire": wire, "link": link, "switch": switch, "setup": setup, "health": health, "prompt": prompt, "answer": answer,
    "repeat": repeat, "speed": speed, "memory": memory, "lost": lost, "continue": continues, "recovery": recovery, "removed": removed, "blocks": blocks,
}  # fmt: skip


def judge(records):
    """Every rule's name with whether it holds and what it saw."""
    said = {}
    for name, rule in RULES.items():
        try:
            said[name] = (True, rule(records))
        except Missed as missed:
            said[name] = (False, str(missed))
        except (KeyError, IndexError, TypeError, ValueError, ZeroDivisionError) as error:
            said[name] = (False, f"no usable record: {type(error).__name__} {error}")
    return said


def read(folder):
    return {path.stem: json.loads(path.read_text("utf-8")) for path in Path(folder).glob("*.json")}


def main(folder):
    said = judge(read(folder))
    for name, (holds, what) in said.items():
        print("PASS" if holds else "FAIL", f"{name}: {what}")
    return 0 if all(holds for holds, _ in said.values()) else 1


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1]))
