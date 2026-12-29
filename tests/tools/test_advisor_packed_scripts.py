"""Run the packed advisor's box scripts with stand-ins for python and ctest.

    python3 test_advisor_packed_scripts.py STANDIN      (ctest: advisor_packed_scripts)

STANDIN is the built tests/program_standin.cpp, which says what a stand-in's lines mean. On Windows the scripts run in
Windows PowerShell, which every Windows has, and elsewhere in pwsh. Without one the test ends with 77: skipped.
"""

import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
WINDOWS = os.name == "nt"
POWERSHELL = shutil.which("powershell" if WINDOWS else "pwsh")
STANDIN = Path(sys.argv.pop(1)).resolve()


class PackedScriptsTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.calls = self.root / "calls"

    def powershell(self, script, *args, **programs):
        """A program is what its stand-in does, bytes that cannot start, or None when it is not installed."""
        bin_ = self.root / "bin"
        shutil.rmtree(bin_, ignore_errors=True)
        bin_.mkdir()
        for name, body in programs.items():
            if body is None:
                continue
            if isinstance(body, str):
                (self.root / f"{name}.does").write_bytes(body.encode())
                body = STANDIN.read_bytes()
            program = bin_ / (name + ".exe" * WINDOWS)
            program.write_bytes(body)
            program.chmod(0o700)
        run = [POWERSHELL, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File"]
        return subprocess.run(
            [*run, SCRIPTS / script, *args],
            env={**os.environ, "PATH": str(bin_), "STANDIN": str(self.root)},
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
        )

    def half(self, body, *args):
        pack, work = self.root / "pack", self.root / "work"
        pack.mkdir(exist_ok=True)
        work.mkdir(exist_ok=True)
        (pack / "manifest.json").write_text("{}")
        pin = hashlib.sha256(b"{}").hexdigest()
        settings = ["-Stage", "1", "-Build", self.root, "-Pin", pin, "-Work", work]
        settings += ["-Half", pack, "-Reference", "r", "-ReferencePin", "p"]
        return self.powershell("advisor_packed_half.ps1", *settings, *args, python=body)

    def pair(self, body, stage, port, *args, **files):
        """`body` is the pair program's; the inventory passes unless files name another exit code for it."""
        pack, work = self.root / files.pop("pack", "pack"), self.root / "a work"
        pack.mkdir(exist_ok=True)
        (pack / "manifest.json").write_text("{}")
        inventory, end = files.pop("inventory", 0), files.pop("end", "")
        pin = files.pop("pin", hashlib.sha256(b"{}").hexdigest())
        jobs = '{"id":1}\n{"id":2}\n'
        for name, text in {"key": "", "peers": "", "jobs": jobs, **files}.items():
            (self.root / name).write_text(text)
        (self.root / "ragon-advisor-packed.exe").touch()
        settings = ["-Stage", str(stage), "-Address", f"127.0.0.1:{port}"]
        settings += ["-Build", self.root, "-Work", work, "-Half", f"{pack}{end}"]
        settings += ["-Pin", pin]
        for name in ("Key", "Peers") if stage else ("Key", "Peers", "Jobs"):
            settings += [f"-{name}", self.root / name.lower()]
        body = f"when inventory out reading\nwhen inventory exit {inventory}\n{body}"
        return self.powershell("advisor_packed_pair.ps1", *settings, *args, python=body)

    def test_the_pair_runs_only_after_its_preflight(self):
        with socket.create_server(("127.0.0.1", 0)) as back:
            port = back.getsockname()[1]
            taken = self.pair("exit 0", 1, port, inventory=1)
            self.assertEqual(taken.returncode, 1)
            # Every reason at once, and the inventory is the only program that ran.
            self.assertEqual(taken.stdout.count("refused: "), 2, taken.stdout)
            self.assertIn(f"cannot listen on 127.0.0.1:{port}", taken.stdout)
            self.assertIn("this box: reading", taken.stdout)
            self.assertNotIn("--packed-check serve", self.calls.read_text())
            checked = self.pair("exit 0", 0, port, "-Check")
            self.assertEqual(checked.returncode, 0, checked.stdout + checked.stderr)
            self.assertNotIn("--packed-check drive", self.calls.read_text())
            other = self.pair("exit 0", 0, port, "-Check", pin="0" * 64)
            self.assertIn(f"is not the pack {'0' * 64}", other.stdout)
            self.assertEqual(other.returncode, 1)
        gone = self.pair("exit 0", 0, port)
        self.assertEqual(gone.returncode, 1)
        self.assertIn("stage 1 is not loaded", gone.stdout)
        self.assertNotIn("--packed-check drive", self.calls.read_text())
        served = self.pair("err note\nexit 75", 1, port)
        self.assertEqual(served.returncode, 75, served.stdout + served.stderr)
        self.assertIn("note", served.stdout)
        self.assertIn(f"--listen 127.0.0.1:{port}", self.calls.read_text())

    def test_a_path_reaches_the_program_as_it_was_given(self):
        with socket.create_server(("127.0.0.1", 0)) as free:
            port = free.getsockname()[1]
        # No path on Windows has a quote in it.
        for pack in ("pack", "a b c pack" if WINDOWS else 'a "b c" pack'):
            for end in ("", "\\", "\\\\"):
                self.pair("args", 1, port, pack=pack, end=end)
                given = f"<--ckpt>\n<{self.root / pack}{end}>\n<--link-key>\n"
                self.assertIn(given, self.calls.read_text())

    def test_the_front_passes_only_with_every_answer(self):
        with socket.create_server(("127.0.0.1", 0)) as back:
            port = back.getsockname()[1]
            up = 'out {"state":"up"}\n'
            answer = 'answer {"id":1,"ids":[5],"text":"\u00e9"}'
            lost = 'out {"id":1,"ids":[5]}\nout {"id":2,"error":"link","why":""}\nread'
            for body, code in (
                (answer, 0),
                (answer.replace("[5]", "[0]"), 0),
                (lost, 1),
                ("read\nexit 75", 75),
            ):
                run = self.pair(up + body, 0, port)
                self.assertEqual(run.returncode, code, run.stdout + run.stderr)

    def test_half_keeps_the_exit_code_and_every_line(self):
        for code in (0, 1, 75):
            run = self.half(f"out to-stdout\nerr to-stderr\nexit {code}")
            log = (self.root / "work/half.log").read_text()
            self.assertEqual(run.returncode, code, run.stdout + run.stderr)
            for line in ("to-stdout", "to-stderr", f"exit={code}"):
                self.assertIn(line, log)
        self.assertEqual(log.count("exit="), 3)
        self.assertEqual(len(self.calls.read_text().splitlines()), 3)
        self.assertIn("--packed-check half", self.calls.read_text())

    @unittest.skipUnless(os.path.exists("/dev/full"), "needs a full device")
    def test_a_lost_log_is_no_pass(self):
        (self.root / "work").mkdir()
        (self.root / "work/half.log").symlink_to("/dev/full")
        run = self.half("out checked")
        self.assertEqual(run.returncode, 1, run.stdout + run.stderr)

    def test_a_foreign_file_is_not_written_over(self):
        self.assertEqual(self.half("exit 0").returncode, 0)
        config = self.root / "work/packed-check.toml"
        self.assertIn("advisor_windows_pair = true", config.read_text())
        config.write_text("another")
        self.assertEqual(self.half("exit 0").returncode, 1)
        self.assertEqual(config.read_text(), "another")
        self.assertEqual(len(self.calls.read_text().splitlines()), 1)

    def test_minutes_fit_the_box_hold(self):
        run = self.half("exit 0", "-Minutes", "46")
        self.assertEqual(run.returncode, 1)
        self.assertFalse(self.calls.exists())

    def test_every_fixture_must_run_and_pass(self):
        def fixtures(python, ctest="exit 0"):
            args = ("-Build", self.root)
            script = "advisor_packed_fixtures.ps1"
            run = self.powershell(script, *args, python=python, ctest=ctest)
            return run.returncode

        self.assertEqual(fixtures("exit 0"), 0)
        self.assertEqual(self.calls.read_text().count("--no-tests=error"), 8)
        self.assertEqual(self.calls.read_text().count("--long"), 2)
        self.assertEqual(fixtures("exit 77"), 1, "a skipped long fixture passed")
        self.assertEqual(fixtures("exit 0", "exit 8"), 1)

    def shared(self, *args, start=12832768, window=64 << 20, blocks=(0, 0, 0), copy=0, body=None, edit=None, script="advisor_shared_memory.ps1"):
        """The measurement with a probe that reads these changes: of the start, of each window and of each device block.

        edit: (sequence, a function that changes the list of its lines)."""
        lines, held = [], 0

        def step(what, name, change):
            nonlocal held
            held += change
            lines.append(f"when {what} out {name:<34} shared={held} change={change} adapter_used_mib=1 free_mib=2")

        for what in ("start", "load", "device"):
            held = 0
            step(what, "before", 0)
            step(what, "packed_start", start)
            if what != "device":
                for i in range(1, 5):
                    step(what, f"window {i}", window)
            sizes = {"start": blocks[:1], "load": blocks[-1:], "device": blocks}[what]
            for gib, change in zip({"start": (1,), "load": (83,), "device": (1, 4, 8)}[what], sizes, strict=True):
                step(what, f"{gib} GiB on the device", change)
                step(what, "1 GiB filled" if what != "device" else "1 GiB of it filled", 0)
            if what != "device":
                step(what, "64 MiB copied from a window", copy)
            step(what, "freed", 0)
        # The first use of a pinned buffer costs 64 MiB, and the repeated operations after it nothing.
        held = 0
        for name, change in (("before", 0), ("packed_start", start), ("4 KiB pinned, 4 KiB on the device", 64 << 20)):
            step("counts", name, change)
        for name in ("fill", "copy from pinned", "kernel", "copy to plain"):
            step("counts", f"{name} 4096 times", 0)
        step("counts", "freed", -(64 << 20))
        if edit:
            chosen = f"when {edit[0]} "
            mine = [line for line in lines if line.startswith(chosen)]
            lines = [line for line in lines if not line.startswith(chosen)] + edit[1](mine)
        body = body or "\n".join([*lines, "out end"])
        program = {"ragon-shared-memory-probe": body}
        run = self.powershell(script, "-Build", self.root / "bin", *args, **program)
        return run.returncode, run.stdout.strip().splitlines()[-1], run.stdout + run.stderr

    def test_a_window_without_its_one_reading_names_no_rule(self):
        def at(lines, i):
            return next(k for k, line in enumerate(lines) if f"out window {i} " in line)

        def without(i):
            return lambda x: x[: at(x, i)] + x[at(x, i) + 1 :]

        def after_the_blocks(lines):
            k = at(lines, 4)
            return [*lines[:k], *lines[k + 1 :], lines[k]]

        def before_the_start(lines):
            k = at(lines, 1)
            return [lines[k], *lines[:k], *lines[k + 1 :]]

        def another(name):
            return lambda x: [*x[: at(x, 4) + 1], x[at(x, 4)].replace("window 4", name), *x[at(x, 4) + 1 :]]

        kinds = {f"window {i} is missing": without(i) for i in range(1, 5)}
        kinds |= {
            "none is there": lambda x: [line for line in x if "out window" not in line],
            "window 2 twice": lambda x: [*x[: at(x, 2)], x[at(x, 2)], *x[at(x, 2) :]],
            "windows 2 and 3 exchanged": lambda x: [*x[: at(x, 2)], x[at(x, 3)], x[at(x, 2)], *x[at(x, 4) :]],
            "window 4 after the device block": after_the_blocks,
            "window 1 before the start": before_the_start,
            "a fifth window": another("window 5"),
            "a tenth window": another("window 10"),
            "window 3 without a number": lambda x: [re.sub(r"shared=\d+", "shared=?", y) if "window 3 " in y else y for y in x],
            "window 3 cut off": lambda x: [y.partition(" shared=")[0] if "window 3 " in y else y for y in x],
            "window 3 beyond any number": lambda x: [re.sub(r"shared=\d+", "shared=" + "9" * 30, y) if "window 3 " in y else y for y in x],
            "a second line of window 3 without a number": lambda x: [*x[: at(x, 4)], x[at(x, 3)].partition(" shared=")[0], *x[at(x, 4) :]],
        }
        for kind, change in kinds.items():
            for what in ("start", "load"):
                with self.subTest(kind=kind, sequence=what):
                    code, last, said = self.shared("-Load", "83", edit=(what, change))
                    self.assertEqual((code, last), (1, "rule=none"), said)
                    self.assertEqual(said.count("rule="), 1, said)
                    self.assertIn("window 1 to window 4", said)

    def test_the_shared_memory_measurement_claims_nothing_about_dedicated_memory(self):
        for script, more in (("advisor_shared_memory.ps1", ()), ("../runs/4914.ps1", ("-Step", "shared"))):
            code, last, said = self.shared(*more, script=script)
            self.assertEqual(code, 0, said)
            self.assertTrue(last == "rule=A" or "result=PASS" in last, said)
            self.assertIn("says nothing about dedicated memory", said)
            self.assertIn("no proof for #203 or #546", said)

    def run_half(self, *args, judged=0, ended=0, receipts=True, judge="judge.py"):
        """runs/4914.ps1 -Step half with a stand-in for the engine's program and for the judge."""
        pack, work, kit = self.root / "pack", self.root / "work", self.root / "kit"
        for folder in (pack, work, kit):
            folder.mkdir(exist_ok=True)
        (pack / "manifest.json").write_text("{}")
        (kit / "judge.py").write_text("")
        for name in ("receipt.json", "peer.json") if receipts else ():
            (work / name).write_text(f'{{"of":"{name}"}}')
        settings = ["-Step", "half", "-Build", self.root, "-Pin", hashlib.sha256(b"{}").hexdigest(), "-Work", work]
        settings += ["-Half", pack, "-Reference", "r", "-ReferencePin", "p"]
        settings += ["-Judge", kit / judge] if judge else []
        body = f"when judge.py out judged\nwhen judge.py exit {judged}\nout loaded\nexit {ended}"
        run = self.powershell("../runs/4914.ps1", *settings, *args, python=body)
        last = run.stdout.strip().splitlines()[-1]
        self.assertIn(f"result={'FAIL' if run.returncode else 'PASS'} ", last)
        return run.returncode, run.stdout + run.stderr

    def test_the_half_passes_only_with_its_judge(self):
        code, said = self.run_half(receipts=False)
        self.assertEqual(code, 1, said)
        code, said = self.run_half(judge=None)
        self.assertEqual(code, 1, said)
        self.assertIn("-Judge", said)
        code, said = self.run_half(judge="another.py")
        self.assertEqual(code, 1, said)
        self.assertFalse(self.calls.exists(), "the half was loaded without what the judge needs")
        work = self.root / "work"
        code, said = self.run_half(ended=75)
        self.assertEqual(code, 1, said)
        self.assertNotIn("judge.py", self.calls.read_text())
        code, said = self.run_half(judged=1)
        self.assertEqual(code, 1, said)
        code, said = self.run_half()
        self.assertEqual(code, 0, said)
        self.assertIn(f"judge.py 0 half-0 {work} one-box", self.calls.read_text())
        code, said = self.run_half(ended=1)
        self.assertEqual(code, 1, said)
        self.assertEqual(self.calls.read_text().count("judge.py"), 2)
        # One record per block, each from where the one before stopped.
        records = [json.loads((work / f"own-{n}.json").read_text()) for n in (1, 2, 3, 4)]
        self.assertEqual([r["code"] for r in records], ["75", "0", "0", "1"])
        self.assertEqual([r["log_before"] for r in records], [0, *(r["log_after"] for r in records[:3])])
        log = (work / "half.log").read_bytes()
        for n, r in enumerate(records, 1):
            self.assertEqual((r["run"], r["block"], r["role"], r["stage"], r["ran"]), ("half-0", n, "own", 0, True))
            self.assertEqual(r["log_sha"], hashlib.sha256(log[: r["log_after"]]).hexdigest())
            self.assertEqual((r["receipt"], r["peer"]), ('{"of":"receipt.json"}', '{"of":"peer.json"}'))

    def test_the_shared_memory_measurement_names_the_rule(self):
        # The last two: the largest block of `device` is also the one of `load`, and a cost that grows shows in both.
        for rule, readings in (
            ("A", {}),
            ("A", {"start": 13 << 20}),
            ("E", {"start": (13 << 20) + 1}),
            ("D", {"start": 11849728, "copy": 983040}),  # as measured after a start with one use of each kind
            ("B", {"window": (64 << 20) + 1}),
            ("D", {"copy": 4096}),
            ("D", {"blocks": (1363968, 1363968, 1363968)}),
            ("C", {"blocks": (0, 0, 4096)}),
            ("C", {"blocks": (1363968, 5455872, 10911744)}),
        ):
            for args in ((), ("-Load", "83")):
                with self.subTest(rule=rule, readings=readings, args=args):
                    code, last, said = self.shared(*args, **readings)
                    self.assertEqual((code, last), (int(rule != "A"), f"rule={rule}"), said)
        self.assertIn("ragon-shared-memory-probe load 83", self.calls.read_text())
        header = (SCRIPTS.parent / "src/advisor/packed_pressure.hpp").read_text()
        self.assertIn("kRuntimeSharedBytes = size_t(13) << 20;", header, "the loader has another bound than this script")

    def counts(self, change):
        """The measurement with these lines of `counts` changed."""
        return self.shared(edit=("counts", change))

    def test_growth_under_repeated_operations_is_a_step_that_adds_shared_memory(self):
        def row(name, held, change):
            return f"when counts out {name} shared={held} change={change} adapter_used_mib=1 free_mib=2"

        start, grown = 12832768, 983040
        names = ("fill", "copy from pinned", "kernel", "copy to plain")
        for grows in names:
            for at in ("3", "4096", "4096 times"):  # the last: a closing line with a rise of its own
                with self.subTest(grows=grows, at=at):
                    held = start
                    lines = [row("before", 0, 0), row("packed_start", start, start)]
                    lines.append(row("4 KiB pinned, 4 KiB on the device", held, 0))
                    for name in names:
                        change = grown if name == grows else 0
                        held += change
                        if change and at != "4096 times":
                            lines.append(row(f"{name} {at}", held, change))
                            change = 0
                        lines.append(row(f"{name} 4096 times", held, change))
                    code, last, said = self.counts(lambda _, new=lines: [*new, row("freed", held, 0)])
                    self.assertEqual((code, last), (1, "rule=D"), said)
                    self.assertIn(f"after the start: {grows} {at} adds 983040 bytes", said)

    def test_the_first_use_of_the_small_blocks_may_cost_one_window_and_one_mib_once(self):
        blocks, window, start, mib = "4 KiB pinned, 4 KiB on the device", 64 << 20, 12832768, 1 << 20

        def row(name, held, change):
            return f"when counts out {name} shared={held} change={change} adapter_used_mib=1 free_mib=2"

        def measured(rises):
            """`counts` with these rises, a list of (step, change), one after the other."""
            held, lines = start, [row("before", 0, 0), row("packed_start", start, start)]
            for name, change in rises:
                held += change
                lines.append(row(name, held, change))
            return [*lines, row("freed", held, 0)]

        ends = [(f"{name} 4096 times", 0) for name in ("fill", "copy from pinned", "kernel", "copy to plain")]
        cases = {  # name: the block row, further rows before the closing ones, the rule, the bytes named
            "a window": (window, [], "rule=A", 0),
            "as measured, in the block row": (window + 983040, [], "rule=A", 983040),
            "as measured, at the first fill": (window, [("fill 1", 983040)], "rule=A", 983040),
            "one MiB in the block row": (window + mib, [], "rule=A", mib),
            "a byte more in the block row": (window + mib + 1, [], "rule=D", mib + 1),
            "one MiB at the first fill": (window, [("fill 1", mib)], "rule=A", mib),
            "a byte more at the first fill": (window, [("fill 1", mib + 1)], "rule=D", mib + 1),
            "one MiB in both": (window + 65536, [("fill 1", mib - 65536)], "rule=A", mib),
            "a byte more in both": (window + 983040, [("fill 1", mib - 983040 + 1)], "rule=D", mib + 1),
            "a smaller block row leaves no more for the fill": (0, [("fill 1", mib + 1)], "rule=D", mib + 1),
        }
        for name, (first, further, rule, share) in cases.items():
            with self.subTest(name):
                lines = measured([(blocks, first), *further, *ends])
                code, last, said = self.counts(lambda _, new=lines: new)
                self.assertEqual((code, last), (0 if rule == "rule=A" else 1, rule), said)
                self.assertEqual(f"first use of the small blocks: {share} bytes above one window" in said, share > 0, said)
        for name in ("fill 2", "fill 3", "copy from pinned 1", "kernel 1", "copy to plain 1"):
            with self.subTest(later=name):  # one byte at any other repetition is growth
                op = name.rsplit(" ", 1)[0]
                rows = []
                for closing in ends:
                    rows += [(name, 1), closing] if closing[0] == f"{op} 4096 times" else [closing]
                lines = measured([(blocks, window), *rows])
                code, last, said = self.counts(lambda _, new=lines: new)
                self.assertEqual((code, last), (1, "rule=D"), said)
                self.assertIn(f"after the start: {name} adds 1 bytes", said)

    def test_a_reading_that_was_lost_names_no_rule(self):
        """The probe prints a rise only when there is one, so only the totals show that its line is missing."""

        def grown(lines):  # as measured, but at the third fill
            k = next(k for k, line in enumerate(lines) if "out fill 4096 times" in line)
            held = int(re.search(r"shared=(\d+)", lines[k])[1])
            late = f"when counts out fill 3 shared={held + 983040} change=983040 adapter_used_mib=1 free_mib=2"
            rest = [re.sub(r"shared=(\d+)", lambda m: f"shared={int(m[1]) + 983040}", line) for line in lines[k:]]
            return [*lines[:k], late, *rest]

        def lost(lines):
            return [line for line in grown(lines) if "out fill 3 " not in line]

        def misread(lines):
            return [line.replace("change=983040", "change=98304") for line in grown(lines)]

        for name, change, rule in (("seen", grown, "D"), ("lost", lost, "none"), ("misread", misread, "none")):
            with self.subTest(name):
                code, last, said = self.counts(change)
                self.assertEqual((code, last), (1, f"rule={rule}"), said)
                self.assertEqual("a reading is missing before" in said, rule == "none", said)
        for sequence in ("start", "device"):  # the same for a load's own steps

            def without_a_block(lines):
                k = next(k for k, line in enumerate(lines) if "out 1 GiB on the device" in line)
                rise = [re.sub(r"shared=(\d+)", lambda m: f"shared={int(m[1]) + 4096}", line) for line in lines[k + 1 :]]
                return [*lines[: k + 1], *rise]

            with self.subTest(sequence=sequence):
                code, last, said = self.shared(edit=(sequence, without_a_block))
                self.assertEqual((code, last), (1, "rule=none"), said)
                self.assertIn("a reading is missing before", said)

    def test_repeated_operations_that_were_not_measured_name_no_rule(self):
        def broken(lines):
            """The rise is there, and its line is cut."""
            return [*lines[:3], "when counts out fill 3 shared=80928768 change=", *lines[3:]]

        changes = {"unreadable": broken, "nothing": lambda lines: lines[:2] + lines[-1:]}
        for i, name in enumerate(("setup", "fill", "copy from pinned", "kernel", "copy to plain"), 2):
            changes[f"no {name}"] = lambda lines, i=i: lines[:i] + lines[i + 1 :]
        for name, change in changes.items():
            with self.subTest(name):
                code, last, said = self.counts(change)
                self.assertEqual((code, last), (1, "rule=none"), said)

    def receipt(self, issue, *args, **programs):
        run = self.powershell(f"../runs/{issue}.ps1", "-Build", self.root / "bin", *args, **programs)
        said = run.stdout + run.stderr
        lines = run.stdout.strip().splitlines()
        self.assertTrue(lines, said)
        receipt = rf"^RUN-RESULT issue={issue} result=(PASS|FAIL) platform=\w+ head=\w+ needs=[\w-]+$"
        self.assertRegex(lines[-1], receipt, said)
        self.assertEqual(run.returncode, int("result=FAIL" in lines[-1]), said)
        return "result=PASS" in lines[-1], said

    def packed_kernels(self, *args, pair=None, does="out whole rows: pass"):
        """runs/5313.ps1 with the test program's stand-in, and with these lines as the pair's answers."""
        programs = {}
        if does is not None:
            # The script names the program with .exe everywhere, and a stand-in reads the file of its name without it.
            (self.root / "ragon-packed-gpu-tests.does").write_text(does)
            programs = {"ragon-packed-gpu-tests" + ".exe" * (not WINDOWS): does}
        if pair is not None:
            path = self.root / "pair.jsonl"
            path.write_text("".join(line + "\n" for line in pair))
            args = (*args, "-Pair", path)
        return self.receipt(5313, *args, **programs)

    def test_the_packed_kernels_run_passes_only_with_an_answer_in_time(self):
        def answer(**said):
            return json.dumps({"id": "a", "ids": [1, 2], "end": "max_new", "prefill_ms": 5.0, "decode_ms": 100.0, **said})

        head = ("-Head", "c0ffee")
        states = [json.dumps({"state": "loading"}), json.dumps({"state": "loaded"})]
        for name, passes, pair in (
            ("kernels alone", True, None),
            ("in time", True, [*states, answer(), answer(ids=[7])]),
            ("slow", False, [answer(decode_ms=4000.0)]),
            ("no token", False, [answer(ids=[], decode_ms=10)]),  # a whole number: PowerShell refuses to divide it by 0
            ("no token after a good one", False, [answer(), answer(ids=[], decode_ms=10)]),
            ("no time", False, [answer(), answer(decode_ms=0)]),
            ("a failed answer", False, [answer(), json.dumps({"id": "b", "error": "peer_lost", "why": "gone"})]),
            ("no answer", False, states),
            ("cut off", False, [answer(), '{"id":"b","ids":[1']),
        ):
            with self.subTest(name):
                passed, said = self.packed_kernels(*head, pair=pair)
                self.assertEqual(passed, passes, said)
        for does in ("out whole rows: pass\nexit 1", "out other"):
            self.assertFalse(self.packed_kernels(*head, does=does)[0])

    def test_a_run_that_cannot_start_ends_with_its_receipt(self):
        head = ("-Head", "c0ffee")
        self.assertFalse(self.packed_kernels(*head, does=None)[0])
        self.assertFalse(self.packed_kernels(*head, "-Pair", self.root / "missing.jsonl")[0])
        self.assertFalse(self.packed_kernels()[0])  # no -Head, and no git on PATH
        self.assertFalse(self.receipt(4914)[0])

    def test_a_measurement_that_broke_off_names_no_rule(self):
        for body in ("out end\nexit 1", "out nothing", "out end"):
            code, last, said = self.shared(body=body)
            self.assertEqual(code, 1, said)
            self.assertFalse(last.startswith("rule=") and last != "rule=none", said)

    @unittest.skipIf(WINDOWS, "its probe is a shell script")
    def test_runs_that_differ_name_no_rule(self):
        # The third start reads 2 MiB more than the first two.
        script = f"""#!/bin/sh
echo "$1" >> {self.root}/calls
extra=0
[ "$1" = start ] && [ $(/usr/bin/grep -c '^start$' {self.root}/calls) = 3 ] && extra=2097152
held=$((1048576 + extra))
echo "packed_start  shared=$held change=$held x"
[ "$1" = counts ] && for i in "4 KiB pinned, 4 KiB on the device" "fill 4096 times" "copy from pinned 4096 times" \\
  "kernel 4096 times" "copy to plain 4096 times"; do echo "$i  shared=$held change=0 x"; done
[ "$1" = start ] && for i in 1 2 3 4; do held=$((held + 67108864)); echo "window $i  shared=$held change=67108864 x"; done
echo "1 GiB on the device  shared=$held change=0 x"
echo end
"""
        code, last, said = self.shared(body=script.encode())
        self.assertEqual((code, last), (1, "rule=E"), said)

    def test_a_program_that_does_not_start_is_no_pass(self):
        broken = b"\x7fELF"
        for python, ctest in (
            ("exit 0", None),
            (None, "exit 0"),
            ("exit 0", broken),
            (broken, "exit 0"),
        ):
            script, build = "advisor_packed_fixtures.ps1", ("-Build", self.root)
            run = self.powershell(script, *build, python=python, ctest=ctest)
            self.assertEqual(run.returncode, 1, run.stdout + run.stderr)
            self.assertNotIn("every fixture passed", run.stdout)
        for python in (None, broken):
            for more in ((), ("-Inventory",)):
                run = self.half(python, *more)
                self.assertEqual(run.returncode, 1, run.stdout + run.stderr)


if __name__ == "__main__":
    if not POWERSHELL:
        print("skipped: no PowerShell on this machine")
        sys.exit(77)
    unittest.main()
