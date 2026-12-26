"""The pass rules of the advisor pair's night, on records made here: all hold, and each fails alone on what it is for."""

import contextlib
import copy
import io
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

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


def good():
    times = {"p50_ms": 0.4, "p99_ms": 0.9, "n": 200}
    link = {name: times for name in ("ping_idle", "ping_load", "step_1row", "step_4rows", "reconnect")}
    link |= {"verdict": "good", "reason": "", "lost": None, "goodput_MBps": 280.0, "ms_per_token": {"decode_p50": 0.4}}
    ids = REFERENCE["ids"]
    one = {"ids": ids, "digests": ["d"] * len(ids), "end": "stop", "prefill_ms": 1300.0, "decode_ms": 100.0 * (len(ids) - 1)}
    room = done(out=json.dumps({"dedicated_mb": 12288, "host_mb": 10240, "commit_mb": 10240}))
    box = {"state": [], "machine": [], "work": [], "settings": "s", "system": {"service": 0}}
    away = done(1, judge.WITHOUT)
    each = lambda value: {name: copy.deepcopy(value) for name in judge.BOXES}  # noqa: E731
    records = {
        "kit": {"pin": "p"},
        "reference": REFERENCE,
        "halves": {name: f"VERDICT stage {n}: PASS, 14 rules" for n, name in enumerate(judge.BOXES)},
        "interface": each({"Name": "Ethernet", "medium": "802.3", "bps": 2_500_000_000}),
        "link": done(out=json.dumps(link)),
        "switch off": each({"before": box, "setup": done(1, "Enable [features] advisor_windows_pair"), "after": box}),
        "setup": {"front first": away, "back": done(), "front again": done()},
        "stage": each({"build": "e" * 64, "manifest": "p"}),
        "health": {name: done(out=line) for name, line in zip(judge.BOXES, judge.HEALTHY, strict=True)},
        "job": {"tokens": REFERENCE["tokens"], "max_new": REFERENCE["max_new"]},
        "answer": {"answers": [one, one], "rounds": [{"at": 0, "ids": ids}]},
        "memory": each(room),
        "lost": {"before": spoken("a"), "asked_s": 0, "killed_s": 8.0, "ended_s": 9.0, "kill": {"killed": 1},
                 "during": {"status": 503, "body": '{"error": "lost"}'}, "status": away},
        "hook lost": done(out=json.dumps({"systemMessage": judge.NOTICE}), asked=True),
        "recovery": {"start": done(), "front": done(), "after": spoken("a")},
        "removed": each({"remove": done(), "status": done(3)}),
        "before": each(box),
        "after": each(box),
        "hook removed": done(asked=False),
        "blocks": {name: 60 for name in ("link", "setup", "answer", "loss", "remove")},
    }  # fmt: skip
    return json.loads(json.dumps(records))  # as the judge reads them


def other(records, at, rounds=()):
    """The pair picks another token at `at`, and the rounds go on from the reference as the night's program does."""
    ids = list(REFERENCE["ids"])
    ids[at] += 1
    for one in records["answer"]["answers"]:
        one["ids"] = ids[: at + 1] + [1] * (len(ids) - at - 1)
    records["answer"]["rounds"] = [{"at": 0, "ids": ids[: at + 1]}, {"at": at + 1, "ids": REFERENCE["ids"][at + 1 :]}, *rounds]


class JudgeTest(unittest.TestCase):
    def failed(self, change=None):
        records = good()
        if change:
            change(records)
        return [name for name, (holds, _) in judge.judge(records).items() if not holds]

    def test_a_good_night_holds_every_rule(self):
        self.assertEqual(self.failed(), [])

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
        self.assertEqual(self.failed(lambda r: r["blocks"].update(loss=60.01)), ["blocks"])
        self.assertEqual(self.failed(lambda r: r["lost"].update(ended_s=98.0)), [])
        self.assertEqual(self.failed(lambda r: r["lost"].update(ended_s=98.1)), ["lost"])
        self.assertEqual(self.failed(lambda r: r["lost"].update(ended_s=7.9)), ["lost"])

        def slower(records, by):
            records["answer"]["answers"][1]["decode_ms"] *= by

        self.assertEqual(self.failed(lambda r: slower(r, 1.1)), [])
        self.assertEqual(self.failed(lambda r: slower(r, 1.11)), ["speed"])

    def test_a_session_must_go_on_and_say_so(self):
        for wrong in (done(asked=True), done(2, json.dumps({"systemMessage": judge.NOTICE}), asked=True), done(out='{"decision": "block"}', asked=True)):
            self.assertEqual(self.failed(lambda r, wrong=wrong: r.update({"hook lost": wrong})), ["continue"])

    def test_what_setup_brought_must_be_gone(self):
        for name, left in (("state", ["link.key 400"]), ("machine", ["link/link.key 400"]), ("settings", "t"), ("system", {"service": 1})):
            self.assertEqual(self.failed(lambda r, name=name, left=left: r["after"]["back"].update({name: left})), ["removed"], name)

    def test_a_missing_record_never_passes(self):
        for name in good():
            self.assertNotEqual(self.failed(lambda r, name=name: r.pop(name)), [], name)


# A box that takes the lock and then says nothing more, as a connection that hangs.
MUTE = """import sys, time
text = sys.stdin.read()
if '"action": "lock"' in text.splitlines()[-1]:
    print('{"taken": false}')
else:
    time.sleep(20)
"""


class Mute(unittest.TestCase):
    def test_a_connection_that_hangs_ends_with_the_block(self):
        import advisor_pair_night as night

        with tempfile.TemporaryDirectory() as folder:
            box = {"reach": [sys.executable, "-c", MUTE], "python": [], "advisor": ["advisor"], "env": {},
                   "paths": {"state": "s", "machine": "m", "work": "w", "lock": "l", "settings": "c", "separator": "/"}}  # fmt: skip
            said, began = io.StringIO(), time.monotonic()
            with mock.patch.multiple(night, BLOCK_S=1, GIVE_BACK_S=1, GRACE_S=0.5), contextlib.redirect_stdout(said):
                code = night.Night({"label": "test", "front": box, "back": box}, folder).block("remove")
            self.assertLess(time.monotonic() - began, 10)
        self.assertEqual(code, 1)
        self.assertIn("front: NOT GIVEN BACK", said.getvalue())
        self.assertIn("back: NOT GIVEN BACK", said.getvalue())


if __name__ == "__main__":
    unittest.main(verbosity=2)
