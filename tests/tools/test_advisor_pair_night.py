"""The pass rules of the advisor pair's night, on records made here: all hold, and each fails alone on what it is for."""

import contextlib
import copy
import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import advisor_pair_judge as judge  # noqa: E402

REFERENCE = json.loads((ROOT / "tests/glm53/ref/pair_night_reference.json").read_text("utf-8"))
NEAR = [n for n, gap in enumerate(REFERENCE["gaps"]) if gap <= judge.GAP]
CLEAR = [n for n, gap in enumerate(REFERENCE["gaps"]) if gap > judge.GAP]



def done(code=0, out="", **more):
    return {"exit": code, "out": out, "err": "", "seconds": 1.0, **more}


def spoken(text):
    return {"status": 200, "body": json.dumps({"choices": [{"message": {"content": text}}]}), "seconds": 9.0}


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def good():
    ms = {"p50_ms": 0.4, "p99_ms": 0.9}
    counts = {"ping_idle": 10, "ping_load": 10, "step_1row": 200, "step_4rows": 200, "reconnect": 5}
    link = {name: {**ms, "n": n} for name, n in counts.items()}
    link["step_1row"]["wire_bytes"] = 33176
    link |= {"verdict": "good", "reason": "", "lost": None, "goodput_MBps": 280.0}
    ids = REFERENCE["ids"]
    one = {"ids": ids, "digests": ["d"] * len(ids), "end": "stop", "prefill_ms": 1300.0, "decode_ms": 100.0 * (len(ids) - 1)}
    room = [done(out=json.dumps({"stage": n, "dedicated_mb": 12288, "host_mb": 10240, "commit_mb": 10240})) for n in range(2)]
    box = {"state": [], "machine": [], "work": [], "settings": digest("s"), "system": {"service": 0, "rules": [], "programs": 0}, "guard": 0}
    away = done(1, judge.WITHOUT)
    each = lambda value: {name: copy.deepcopy(value) for name in judge.BOXES}  # noqa: E731
    halves = {name: f"PASS all\nVERDICT stage {n}: PASS, 14 rules\n" for n, name in enumerate(judge.BOXES)}
    names = {"kit": "k", "engine": "e", "probe": "p", "pin": "m"}
    cable = {"Name": "Ethernet", "medium": "802.3", "bps": 2_500_000_000, "route": "Ethernet"}
    records = {
        "night": {"id": "n", "what": "all", "return_s": 900},
        "kit": {**{name: digest(text) for name, text in names.items()}, "reference": judge.sha(REFERENCE), **{f"{name} half": digest(text) for name, text in halves.items()}},
        "reference": REFERENCE,
        "halves": halves,
        "interface": each({"before": {**cable, "sent": 7, "received": 7}, "after": {**cable, "sent": 7 + 1_400_000_000, "received": 7 + 1_400_000_000}}),
        "link": done(out=json.dumps(link)),
        "switch off": each({"before": box, "setup": done(1, "Enable [features] advisor_windows_pair"), "after": box}),
        "setup": {"front first": away, "back": done(), "front again": done()},
        "stage": each({"build": digest("e"), "now": digest("e"), "manifest": digest("m")}),
        "health": {name: done(out=line) for name, line in zip(judge.BOXES, judge.HEALTHY, strict=True)},
        "job": {"tokens": REFERENCE["tokens"], "max_new": REFERENCE["max_new"]},
        "answer": {"answers": [{"id": "first", **one}, {"id": "second", **one}], "rounds": [{"at": 0, "ids": ids}], "exit": 0},
        "memory": dict(zip(judge.BOXES, room, strict=True)),
        "lost": {"before": spoken("a"), "sent_s": 0.5, "killed_s": 8.0, "acked_s": 8.4, "ended_s": 9.0, "open": True, "kill": {"killed": 1, "pid": 7, "gone": True},
                 "during": {"status": 503, "body": '{"error": "lost"}'}, "status": away, "status_s": 1.0},
        "hook lost": done(out=json.dumps({"systemMessage": judge.NOTICE}), asked=True),
        "recovery": {"start": done(), "back": done(out=judge.HEALTHY[1]), "front": done(out=judge.HEALTHY[0]), "after": spoken("a")},
        "removed": each({"remove": done(), "status": done(3)}),
        "returned": each({"state": "returned", "left": [], "why": "the night was over"}),
        "before": each(box),
        "after": each(box),
        "hook removed": done(asked=False),
        "blocks": {name: {"minutes": minutes, "failed": None, "locks": each(True), "why": []} for name, minutes in judge.MINUTES.items()},
    }  # fmt: skip
    return json.loads(json.dumps(records))  # as the judge reads them


def other(records, at, rounds=()):
    """The pair picks another token at `at`, and the rounds go on from the reference as the night's program does."""
    ids = list(REFERENCE["ids"])
    ids[at] += 1
    for one in records["answer"]["answers"]:
        one["ids"] = ids[: at + 1] + [1] * (len(ids) - at - 1)
    records["answer"]["rounds"] = [{"at": 0, "ids": ids[: at + 1]}, {"at": at + 1, "ids": REFERENCE["ids"][at + 1 :]}, *rounds]


def inside(record, change):
    """Changes what a command printed as JSON."""
    said = json.loads(record["out"])
    change(said)
    record["out"] = json.dumps(said)


def of_link(change):
    return lambda r: inside(r["link"], change)


def of_answer(n, **new):
    return lambda r: r["answer"]["answers"][n].update(new)


# Each rule, and a night on which it alone is broken.
BROKEN = {
    "halves": lambda r: r["halves"].update(back="VERDICT stage 1: MISS rows"),
    "wire": lambda r: r["interface"]["back"]["after"].update(medium="Native 802.11"),
    "link": lambda r: (r["link"].update(exit=4), inside(r["link"], lambda got: got.update(verdict="refused", reason="slow"))),
    "switch": lambda r: r["switch off"]["back"]["after"]["machine"].append("pair/offer.json 90"),
    "setup": lambda r: r["stage"]["back"].update(build=digest("another")),
    "health": lambda r: r["health"]["back"].update(exit=1),
    "prompt": lambda r: r["job"]["tokens"].append(1),
    "answer": of_answer(0, end="max_new"),
    "repeat": of_answer(1, digests=["x"] * len(REFERENCE["ids"])),
    "speed": of_answer(1, decode_ms=1.0),
    "memory": lambda r: inside(r["memory"]["back"], lambda got: got.update(commit_mb=10239)),
    "lost": lambda r: r["lost"]["during"].update(status=200),
    "continue": lambda r: r["hook lost"].update(out=""),
    "recovery": lambda r: r["recovery"].update(after=spoken("b")),
    "removed": lambda r: r["after"]["back"]["system"]["rules"].append("Ragon-Advisor-Link"),
    "blocks": lambda r: r["blocks"]["setup"].update(minutes=55.01),
}


# Where each command of a night says how it ended.
COMMANDS = {
    "the probe": lambda r: r["link"],
    "the engine that answered": lambda r: r["answer"],
    "the hook after the loss": lambda r: r["hook lost"],
    "the hook after the removal": lambda r: r["hook removed"],
    "status after the loss": lambda r: r["lost"]["status"],
    "the start after the loss": lambda r: r["recovery"]["start"],
    "status after the start": lambda r: r["recovery"]["front"],
    "the lost half's status after the start": lambda r: r["recovery"]["back"],
    **{f"setup: {name}": lambda r, name=name: r["setup"][name] for name in ("front first", "back", "front again")},
    **{f"{box}: setup with the switch off": lambda r, box=box: r["switch off"][box]["setup"] for box in judge.BOXES},
    **{f"{box}: {name}": lambda r, box=box, name=name: r[name][box] for box in judge.BOXES for name in ("health", "memory")},
    **{f"{box}: {name}": lambda r, box=box, name=name: r["removed"][box][name] for box in judge.BOXES for name in ("remove", "status")},
}

# Records that say less than a rule needs: each was once accepted, or could have been. The rules that then do not hold.
UNSURE = {
    "a later miss under a half's pass": (lambda r: r["halves"].update(back=r["halves"]["back"] + "VERDICT stage 1: FAIL\n"), {"halves"}),
    "another verdict than the kit's": (lambda r: r["halves"].update(back="VERDICT stage 1: PASS, 14 rules"), {"halves"}),
    "nothing known of a box before": (lambda r: r["before"].update(back={}), {"removed"}),
    "a part of a box not read before": (lambda r: r["before"]["back"].pop("system"), {"removed"}),
    "one answer twice": (of_answer(1, id="first"), {"answer", "repeat", "speed", "cable"}),
    "an answer without its digests": (of_answer(0, digests=[]), {"answer", "repeat", "speed", "cable"}),
    "no memory reading": (lambda r: r["memory"]["front"].update(out='{"stage": 0, "dedicated_mb": Infinity, "host_mb": Infinity, "commit_mb": Infinity}'), {"memory"}),
    "the other box's memory": (lambda r: r["memory"].update(back=r["memory"]["front"]), {"memory"}),
    "a name twice": (lambda r: r["memory"]["front"].update(out=r["memory"]["front"]["out"][:-1] + ', "host_mb": 99999}'), {"memory"}),
    "a block that ended before it began": (lambda r: r["blocks"]["loss"].update(minutes=-1), {"blocks"}),
    "no measured step": (of_link(lambda got: got["step_1row"].update(n=0)), {"wire", "link", "speed", "cable"}),
    "one step fewer": (of_link(lambda got: got["step_4rows"].update(n=199)), {"wire", "link", "speed", "cable"}),
    "no time of 99 %": (of_link(lambda got: got["ping_load"].update(p99_ms=None)), {"wire", "link", "speed", "cable"}),
    "99 % faster than half": (of_link(lambda got: got["ping_idle"].update(p99_ms=0.1)), {"wire", "link", "speed", "cable"}),
    "steps of another size": (of_link(lambda got: got["step_1row"].update(wire_bytes=20480)), {"wire", "link", "speed", "cable"}),
    "the bytes went another way": (lambda r: r["interface"]["front"]["after"].update(sent=8), {"wire", "cable"}),
    "another adapter on the way": (lambda r: r["interface"]["front"]["after"].update(route="Wi-Fi"), {"wire", "cable"}),
    "a status after two minutes": (lambda r: r["lost"]["status"].update(seconds=120), {"lost"}),
    "a status waited for too long": (lambda r: r["lost"].update(status_s=30.1), {"lost"}),
    "an end that nobody saw": (lambda r: r["lost"]["kill"].update(gone=False), {"lost"}),
    "a question that had ended": (lambda r: r["lost"].update(open=False), {"lost"}),
    "a program that was changed after setup": (lambda r: r["stage"]["front"].update(now=digest("x")), {"setup"}),
    "a guard that is still there": (lambda r: r["after"]["front"].update(guard=1), {"removed"}),
    "a box that did not say that it is back": (lambda r: r["returned"]["front"].update(state="returning"), {"removed"}),
}  # fmt: skip


def foreign(records):
    """Another reference, with the answers to it."""
    records["reference"] = {**REFERENCE, "ids": [1, 2], "gaps": [100, 100]}
    records["kit"]["reference"] = judge.sha(records["reference"])
    for one in records["answer"]["answers"]:
        one.update(ids=[1, 2], digests=["d", "d"], end="stop")
    records["answer"]["rounds"] = []


class JudgeTest(unittest.TestCase):
    def failed(self, change=None):
        records = good()
        if change:
            change(records)
        return [name for name, (holds, _) in judge.judge(records).items() if not holds]

    def end(self, change=None, night="n"):
        """The judge's program on the records in a folder: its exit code and its last line."""
        records = good()
        if change:
            change(records)
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()) as said:
            for name, record in records.items():
                Path(folder, f"{name}.json").write_text(json.dumps({"night": night if name == "link" else "n", "record": record}))
            code = judge.main(folder)
        return code, said.getvalue().splitlines()[-1], said.getvalue()

    def test_a_good_night_holds_every_rule(self):
        self.assertEqual(self.failed(), [])
        self.assertEqual(self.end()[:2], (0, "VERDICT PASS"))

    def test_each_rule_is_broken_alone(self):
        self.assertEqual(list(BROKEN), list(judge.RULES))
        for name, change in BROKEN.items():
            self.assertEqual(self.failed(change), [name])
            self.assertEqual(self.end(change)[:2], (1, "VERDICT FAIL"), name)

    def test_records_that_say_too_little_never_pass(self):
        for name, (change, rules) in UNSURE.items():
            self.assertEqual(set(self.failed(change)), rules - {"cable"}, name)
            self.assertNotEqual(self.end(change)[0], 0, name)

    def test_what_is_only_unknown_is_open_and_not_a_miss(self):
        self.assertEqual(self.end(UNSURE["no measured step"][0])[:2], (2, "VERDICT OPEN"))
        self.assertEqual(self.end(lambda r: r.pop("memory"))[:2], (2, "VERDICT OPEN"))

    def test_a_command_without_an_exit_code_is_open(self):
        for name, of in COMMANDS.items():
            self.assertEqual(self.end(lambda r, of=of: of(r).pop("exit"))[:2], (2, "VERDICT OPEN"), name)
            for wrong in (False, True, None, "0", 0.0):
                self.assertEqual(self.end(lambda r, of=of, wrong=wrong: of(r).update(exit=wrong))[:2], (2, "VERDICT OPEN"), (name, wrong))

    def test_a_command_that_failed_is_a_miss(self):
        for name, of in COMMANDS.items():
            self.assertEqual(self.end(lambda r, of=of: of(r).update(exit=23))[:2], (1, "VERDICT FAIL"), name)

    def test_a_driver_that_failed_is_a_miss_whatever_its_exit_code(self):
        for change in ({"exit": 0}, {"exit": None}, {"exit": 23}, {"exit": 0, "answers": []}):
            self.assertEqual(self.end(lambda r, change=change: r["answer"].update(change, failed="the engine ended"))[:2], (1, "VERDICT FAIL"), change)

    def test_after_the_restart_both_halves_say_that_they_are_well(self):
        for box in judge.BOXES:
            for change in ({"exit": 1}, {"out": "Status: not running"}):
                end = self.end(lambda r, box=box, change=change: r["recovery"][box].update(change))
                self.assertEqual(end[:2], (1, "VERDICT FAIL"), (box, change))
                self.assertIn(f"FAIL recovery: {box} did not come back", end[2])

    def test_a_block_that_failed_or_kept_a_lock_is_a_miss(self):
        for name in judge.MINUTES:
            for change in ({"failed": "Broken: stopped"}, {"locks": {"front": True, "back": False}}, {"locks": {"front": False}}):
                end = self.end(lambda r, name=name, change=change: r["blocks"][name].update(change))
                self.assertEqual(end[:2], (1, "VERDICT FAIL"), (name, change))
                self.assertIn(f"FAIL blocks: {name}: ", end[2])

    def test_a_block_that_does_not_say_what_became_of_it_is_open(self):
        for name in judge.MINUTES:
            for change in ({"locks": {}}, {"locks": {"front": True}}, {"locks": {"front": True, "back": None}}, {"locks": {"front": True, "back": 1}}):
                self.assertEqual(self.end(lambda r, name=name, change=change: r["blocks"][name].update(change))[:2], (2, "VERDICT OPEN"), (name, change))
            taken = self.end(lambda r, name=name: r["blocks"][name].update(locks={"front": True, "back": "another's"}))
            self.assertEqual(taken[0], 0 if name == "remove" else 2, name)  # only the removal does not wait for another job
            for part in ("failed", "locks", "minutes"):
                self.assertEqual(self.end(lambda r, name=name, part=part: r["blocks"][name].pop(part))[:2], (2, "VERDICT OPEN"), (name, part))

    def test_the_trial_is_judged_by_its_block_too(self):
        def trial(change):
            def of(r):
                r["night"]["what"] = "trial"
                r["blocks"] = {"link": r["blocks"]["link"]}
                r["alone"] = dict.fromkeys(judge.BOXES, 700)
                for box in judge.BOXES:
                    r["returned"][box]["why"] = "the controlling host was not heard of any more"
                change(r)

            return self.end(of)[:2]

        self.assertEqual(trial(lambda _: None), (0, "VERDICT PASS of the trial"))
        self.assertEqual(trial(lambda r: r["blocks"]["link"]["locks"].update(back=False)), (1, "VERDICT FAIL of the trial"))
        self.assertEqual(trial(lambda r: r["blocks"].clear()), (2, "VERDICT OPEN of the trial"))

    def test_records_of_two_nights_are_no_night(self):
        self.assertEqual(self.end(night="another")[0], 2)

    def test_only_the_shipped_reference_counts(self):
        self.assertEqual(self.failed(foreign), ["prompt", "answer"])

    def test_the_cable_is_judged_for_a_token_and_for_a_piece_of_a_prompt(self):
        said = self.end()[2]
        self.assertIn("a token (32,864 bytes): 0.40 of 100.0 ms are the cable (0 %), not the limit", said)
        self.assertIn("16 MiB of a prompt (512 rows): 59.92 of 5282.5 ms are the cable (1 %), not the limit", said)
        self.assertIn("which LIMITS it", self.end(of_link(lambda got: got["step_1row"].update(p50_ms=50.0, p99_ms=60.0)))[2])
        self.assertIn("which LIMITS it", self.end(of_link(lambda got: got.update(goodput_MBps=6.0)))[2])

    def test_the_verdict_names_what_was_run(self):
        said = self.end()[2]
        for value in good()["kit"].values():
            self.assertIn(value, said)

    def test_the_reference_is_the_one_that_was_measured(self):
        self.assertEqual(judge.sha(REFERENCE["tokens"]), REFERENCE["prompt_sha256"])
        self.assertEqual(len(REFERENCE["ids"]), len(REFERENCE["gaps"]))
        self.assertIn(REFERENCE["ids"][-1], REFERENCE["stop"])
        # Where the rule has a say: most places, so that a broken pair cannot pass.
        self.assertGreater(len(CLEAR), len(REFERENCE["ids"]) / 2)

    def test_another_token_is_allowed_only_where_the_reference_was_close(self):
        self.assertEqual(self.failed(lambda r: other(r, NEAR[0])), [])
        self.assertEqual(self.failed(lambda r: other(r, CLEAR[0])), ["answer"])

    def test_every_token_of_the_reference_is_compared(self):
        def cut(records):
            other(records, NEAR[0])
            records["answer"]["rounds"][1]["ids"].pop()

        def skipped(records):
            other(records, NEAR[0])
            records["answer"]["rounds"][1]["at"] += 1

        self.assertEqual(self.failed(cut), ["answer"])
        self.assertEqual(self.failed(skipped), ["answer"])

    def test_an_answer_that_was_cut_is_not_whole(self):
        self.assertEqual(self.failed(lambda r: r["answer"]["answers"][0].update(end="max_new")), ["answer"])

    def test_each_floor_is_exact(self):
        for name in ("dedicated_mb", "host_mb", "commit_mb"):
            for box in judge.BOXES:

                def less(records, box=box, name=name):
                    room = json.loads(records["memory"][box]["out"])
                    room[name] -= 1
                    records["memory"][box]["out"] = json.dumps(room)

                self.assertEqual(self.failed(less), ["memory"], (box, name))

    def test_the_limits_of_time(self):
        for name, minutes in judge.MINUTES.items():
            self.assertEqual(self.failed(lambda r, name=name, m=minutes: r["blocks"][name].update(minutes=m + 0.01)), ["blocks"])
        self.assertEqual(self.failed(lambda r: r["lost"].update(ended_s=98.0)), [])
        self.assertEqual(self.failed(lambda r: r["lost"].update(ended_s=98.1)), ["lost"])
        self.assertEqual(self.failed(lambda r: r["lost"].update(ended_s=7.9)), ["lost"])
        self.assertEqual(self.failed(lambda r: r["lost"].update(status_s=30.0)), [])

        def slower(records, by):
            records["answer"]["answers"][1]["decode_ms"] *= by

        self.assertEqual(self.failed(lambda r: slower(r, 1.1)), [])
        self.assertEqual(self.failed(lambda r: slower(r, 1.11)), ["speed"])

    def test_a_session_must_go_on_and_say_so(self):
        for wrong in (done(asked=True), done(2, json.dumps({"systemMessage": judge.NOTICE}), asked=True), done(out='{"decision": "block"}', asked=True)):
            self.assertEqual(self.failed(lambda r, wrong=wrong: r.update({"hook lost": wrong})), ["continue"])

    def test_what_setup_brought_must_be_gone(self):
        for name, left in (("state", ["link.key 400"]), ("machine", ["link/link.key 400"]), ("settings", digest("t")), ("system", {"service": 1, "rules": [], "programs": 0})):
            self.assertEqual(self.failed(lambda r, name=name, left=left: r["after"]["back"].update({name: left})), ["removed"], name)

    def test_a_missing_record_never_passes(self):
        for name in good():
            self.assertNotEqual(self.end(lambda r, name=name: r.pop(name))[0], 0, name)


if __name__ == "__main__":
    unittest.main(verbosity=2)
