"""Join the three stages of the Mac chain as three processes over the encrypted link, and lose them.

FIXTURE KEYGEN FIXTURES [BUILT] [-- TEST ...]: FIXTURE is ragon-mac-stage-chain-cli, whose stages compute on the CPU. With BUILT, a
Mac's own ragon-mac-stage, the stages compute on its GPU, and so does the answer they are compared with.

The commands are also the node's own, word for word, and every option is held against mac_stage_options.json, the list
the node's tests use too.
"""

import hashlib
import json
import os
import re
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from contextlib import suppress
from pathlib import Path

import ports

FIXTURE, KEYGEN, FIXTURES = sys.argv[1:4]
del sys.argv[1:4]
BUILT = sys.argv.pop(1) if len(sys.argv) > 1 and sys.argv[1] != "--" else None

SWITCH = "RAGON_ADVISOR_MAC_CHAIN"
# 45 tokens: the sparse layers choose among their groups from token 36 on. 95 is the end of text.
PROMPTS = [[95 if i == 20 else (i * (37 + 6 * k) + i * i * 5 + 11 + 17 * k) % 95 for i in range(45)] for k in range(3)]
TOKENS = ";".join(",".join(map(str, p)) for p in PROMPTS)
MAX_NEW = 8
NORM = "mlp_hyper_connection.hc_norm.weight"  # a value for each of a row's
ROW = 512  # bytes of a position between two stages of the small checkpoint: 4 streams of 64 values in BF16
START_S = 300  # what a step may take: a busy machine needs minutes, and a hang still ends below the CTest's own limit
CHATS = json.loads((Path(FIXTURES) / "chat.json").read_text())  # as the checkpoint's own template renders them
OPTIONS = json.loads((Path(__file__).parent / "mac_stage_options.json").read_text())
STREAM = OPTIONS["output"]["stream_switch"]
MARKS = ("<|im_start|>", "<|im_end|>", "<think>", "</think>")


def tokenizer():
    """Qwen's tokenizer.json with a token for each character of CHATS and each mark, below the end of text."""
    whole = json.loads((Path(FIXTURES).parent / "server/qwen38_text/tokenizer.json").read_text())
    texts = "".join(text for chat in CHATS for text in chat["text"].values())
    for mark in MARKS:
        texts = texts.replace(mark, "")
    ids = {token: i for i, token in enumerate([*sorted(set(texts)), *MARKS])}
    assert len(ids) <= 95 and "".join(ids).isascii()
    written = {" ": "\u0120", "\n": "\u010a"}  # as the format spells these two bytes
    whole["model"].update(vocab={written.get(c, c): i for c, i in ids.items() if c not in MARKS}, merges=[])
    whole["added_tokens"] = [token | {"id": ids[token["content"]]} for token in whole["added_tokens"] if token["content"] in MARKS]
    return whole, ids


TOKENIZER, IDS = tokenizer()


def ids_of(text):
    return [IDS[part] for part in re.findall("|".join(map(re.escape, MARKS)) + "|(?s:.)", text)]


def sha_of(ids):
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()


class Relay:
    """An address of the test's own in front of a stage: it can wait, stop passing bytes, or call back after some."""

    def __init__(self, delay=0.0):
        self.own = socket.create_server(("127.0.0.1", 0))
        self.port = None
        self.delay = delay
        self.stalled = threading.Event()
        self.forward = 0  # bytes passed on to the stage
        self.at = None  # (bytes, call): once that many were passed on
        threading.Thread(target=self._accept, daemon=True).start()

    @property
    def address(self):
        return f"127.0.0.1:{self.own.getsockname()[1]}"

    def after(self, count, call):
        self.at = (self.forward + count, call)

    def close(self):
        with suppress(OSError):
            self.own.shutdown(socket.SHUT_RDWR)
        self.own.close()

    def _accept(self):
        with suppress(OSError):  # closed
            while True:
                near = self.own.accept()[0]
                try:
                    far = socket.create_connection(("127.0.0.1", self.port or 1), timeout=5)
                    far.settimeout(None)
                except OSError:
                    near.close()
                    continue
                for a, b, down in ((near, far, True), (far, near, False)):
                    a.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    threading.Thread(target=self._pass, args=(a, b, down), daemon=True).start()

    def _pass(self, a, b, down):
        with suppress(OSError):
            while data := a.recv(1 << 16):
                if self.delay:
                    time.sleep(self.delay)
                if self.stalled.is_set():
                    continue  # the bytes are lost and the connection stays open: only silence tells
                b.sendall(data)
                if down:
                    self.forward += len(data)
                    if self.at and self.forward >= self.at[0]:
                        call, self.at = self.at[1], None
                        call()
        for sock in (a, b):
            with suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)
        a.close()


class MacChain(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)
        cls.root = Path(cls.folder.name)
        cls.ckpt = cls.root / "ckpt"
        cls.ckpt.mkdir()
        cls.asked = [(chat["id"], effort, ids_of(text)) for chat in CHATS for effort, text in chat["text"].items()]
        prompts = ";".join([TOKENS, *(",".join(map(str, ids)) for _, _, ids in cls.asked)])
        subprocess.run([FIXTURE, "--make", cls.ckpt, FIXTURES, prompts], check=True, timeout=START_S)
        (cls.ckpt / "tokenizer.json").write_text(json.dumps(TOKENIZER))
        cls.questions = cls.root / "prompts.jsonl"
        cls.questions.write_text("".join(json.dumps({"id": c["id"], "messages": c["messages"]}) + "\n" for c in CHATS))
        cls.question = cls.root / "question.jsonl"  # the node asks one question a run
        cls.question.write_text(json.dumps({"id": "r", "messages": CHATS[0]["messages"]}) + "\n")
        cls.keys = [cls.root / f"key{i}" for i in range(4)]
        for key in cls.keys:
            subprocess.run([KEYGEN, "-q", "-t", "ed25519", "-N", "", "-C", "fixture", "-f", key], check=True, timeout=START_S)
        whole = subprocess.run(
            [FIXTURE, "--in-turn-metal" if BUILT else "--in-turn", cls.ckpt, prompts, str(MAX_NEW)],
            check=True, capture_output=True, text=True, timeout=START_S,
        )
        cls.whole = [cls.answer(line) for line in whole.stdout.splitlines()]
        cls.whole, chats = cls.whole[:len(PROMPTS)], cls.whole[len(PROMPTS):]
        cls.chats = {(name, effort): answer for (name, effort, _), answer in zip(cls.asked, chats, strict=True)}

    def setUp(self):
        self.running = []
        self.addCleanup(self.end)
        self.relays = {1: Relay(), 2: Relay()}
        for relay in self.relays.values():
            self.addCleanup(relay.close)

    def end(self):
        for proc in self.running:
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=START_S)
            if proc.stdout:
                proc.stdout.close()
            if proc.stderr:
                proc.stderr.close()
        self.running.clear()

    @staticmethod
    def answer(line):
        a = json.loads(line)
        return a["ids"], a["digests"], a["end"]

    def arguments(self, stage, /, **changes):
        o = {"--ckpt": self.ckpt, "--stage": stage, "--link-key": self.keys[stage], "--up-wait": 30}
        o["--link-peers"] = f"{self.keys[stage - 1 if stage else 1]}.pub"
        if stage:
            o["--listen"] = "127.0.0.1:0"
        else:
            o.update({"--tokens": TOKENS, "--max-new": MAX_NEW})
        if stage < 2:
            o["--peer"] = self.relays[stage + 1].address
        if stage == 1:
            o["--next-link-peers"] = f"{self.keys[2]}.pub"
        o.update({f"--{k.replace('_', '-')}": v for k, v in changes.items()})
        return [str(x) for k, v in o.items() if v is not None for x in (k, v)]

    def start(self, stage, /, switch="1", **changes):
        return self.run_program(self.arguments(stage, **changes), switch)

    def run_program(self, arguments, switch="1", stream=None, room=None, stdout=subprocess.PIPE, stall=None,
                    stderr=subprocess.PIPE, failure=None, load_gate=None):
        """`room` is how many blocks a file it writes may have, `stall` how many seconds it waits for a reader that reads nothing."""
        env = {k: v for k, v in os.environ.items() if k not in (SWITCH, STREAM)}
        env.update({k: v for k, v in ((SWITCH, switch), (STREAM, stream), ("FIXTURE_STREAM_STALL_S", stall),
                                      ("FIXTURE_RUN_FAILURE", failure)) if v})
        if load_gate:
            env.update(RAGON_STANDIN_LOADED=str(load_gate[0]), RAGON_STANDIN_GO=str(load_gate[1]))
        full = [] if room is None else ["sh", "-c", f'trap "" XFSZ; ulimit -f {room}; exec "$@"', "sh"]
        proc = subprocess.Popen(
            [*full, BUILT or FIXTURE, *map(str, arguments)], stdout=stdout, stderr=stderr, text=True, env=env,
        )
        self.running.append(proc)
        return proc

    def node(self, stage):
        """What the node starts for a stage, in its order (its process_engine.py); 0 as a port is any free one."""
        layers = ("0-15", "16-31", "32-47")[stage]
        argv = ["--ckpt", self.ckpt, "--stage", stage, "--layers", layers, "--stage-cuts", "16,32"]
        if stage > 0:
            argv += ["--listen", "0"]
        if stage < 2:
            argv += ["--peer", self.relays[stage + 1].address]
        argv += ["--link-key", self.keys[stage], "--link-peers", f"{self.keys[stage - 1 if stage else 1]}.pub"]
        return [*argv, "--next-link-peers", f"{self.keys[2]}.pub"] if stage == 1 else argv

    def asking(self, prompts, effort="low", limit=MAX_NEW):
        """What the node adds to stage 0's command to ask (its stage_generator.py)."""
        return ["--prompts", prompts, "--tokenizer", self.ckpt / "tokenizer.json", "--efforts", effort, "--max-new", limit]

    def node_serves(self):
        for stage in (2, 1):
            self.assertIn("listening on port", self.listening(stage, self.run_program(self.node(stage))))

    def ends(self, proc):
        out, err = proc.communicate(timeout=START_S)
        return proc.returncode, out.splitlines(), err

    def listening(self, stage, proc, stream=None):
        """Wait until the stage listens or has ended, and lead its relay to it. Returns what it said."""
        said = ""
        limit = threading.Timer(START_S, proc.kill)
        limit.start()
        for line in stream or proc.stderr:
            said += line
            if "listening on port" in line:
                self.relays[stage].port = int(line.split()[-1])
                break
        limit.cancel()
        return said

    def serve(self):
        """The receiving stages, the last one first. Returns them by number."""
        stages = {}
        self.said = {}
        for stage in (2, 1):
            stages[stage] = self.start(stage)
            self.said[stage] = self.listening(stage, stages[stage])
        return stages

    def ask(self, **changes):
        driver = self.start(0, **changes)
        out, err = driver.communicate(timeout=START_S)
        return driver.returncode, [self.answer(line) for line in out.splitlines()], err

    def refused(self, stage, code, message, /, **changes):
        proc = self.start(stage, **changes)
        out, err = proc.communicate(timeout=START_S)
        self.assertEqual(proc.returncode, code, err)
        self.assertIn(message, err)
        self.assertEqual(out, "")
        return err

    def test_three_stages_answer_as_one_process(self):
        self.serve()
        rc, answers, err = self.ask()
        self.assertEqual(rc, 0, err)
        self.assertEqual(answers, self.whole)
        for stage, layers, holds in ((0, "0-15", "embedding and n-gram table"), (1, "16-31", ""), (2, "32-47", "head")):
            said = err if stage == 0 else self.said[stage]
            self.assertIn(f"stage {stage}: layers {layers} of 48{', ' if holds else ''}{holds} loaded", said)
            self.assertIn(f"a row is {ROW} bytes", said)
        # Each hop carries every position: the prompts' and all but the last token of each answer.
        rows = sum(len(p) + len(ids) - 1 for p, (ids, _, _) in zip(PROMPTS, answers))
        for hop in self.relays.values():
            self.assertGreaterEqual(hop.forward, rows * ROW)
            self.assertLess(hop.forward, rows * ROW * 1.5 + 100_000)

    def test_the_nodes_commands_answer_a_question(self):
        """All three stages by the node's own commands; one answer in a file, and one as it comes."""
        self.node_serves()
        ids, digests, end = self.chats["question", "low"]
        prompt = next(ids for name, effort, ids in self.asked if (name, effort) == ("question", "low"))
        ask = [*self.node(0), *self.asking(self.question)]
        file = self.root / "whole.jsonl"
        rc, out, err = self.ends(self.run_program([*ask, "--out", file], stream="1"))  # a file is for whole answers
        self.assertEqual((rc, out), (0, []), err)
        [line] = file.read_text().splitlines()
        self.assertEqual(self.answer(line), (ids, digests, end))
        record = json.loads(line)
        for key, value in {"prompt_id": "r", "effort": "low", "max_new": MAX_NEW, "n_prompt": len(prompt),
                           "prompt_sha256": sha_of(prompt)}.items():
            self.assertEqual(record[key], value, key)
        self.assertLessEqual(set(OPTIONS["output"]["answer"]), set(record))

        rc, out, err = self.ends(self.run_program(ask, stream="1"))
        self.assertEqual(rc, 0, err)
        self.assertEqual([json.loads(line) for line in out[:-1]], ids)
        self.assertEqual(self.answer(out[-1]), (ids, digests, end))
        rc, out, err = self.ends(self.run_program(ask, stream="0"))
        self.assertEqual((rc, [self.answer(line) for line in out]), (0, [(ids, digests, end)]), err)

    def test_an_answer_that_cannot_be_written_is_not_a_success(self):
        self.node_serves()
        file = self.root / "full.jsonl"
        proc = self.run_program([*self.node(0), *self.asking(self.question), "--out", file], room=0)
        rc, out, err = self.ends(proc)
        self.assertEqual((rc, out, file.read_text()), (1, [], ""), err)
        self.assertIn(f"cannot write to {file}", err)

    def test_a_token_is_out_before_the_next_one_is_there(self):
        """The link falls silent inside the first of two answers: its tokens so far are out, and the run ends there."""
        self.node_serves()
        ids = self.chats["question", "low"][0]
        self.assertGreater(len(ids), 4)
        relay = self.relays[1]
        relay.delay = 0.1  # each way, so that the second token is still away when the first is read
        driver = self.run_program([*self.node(0), *self.asking(self.questions)], stream="1")
        first = driver.stdout.readline()
        relay.stalled.set()
        threading.Timer(4, relay.stalled.clear).start()  # a link is dead after 3 s of silence
        rc, out, err = self.ends(driver)
        self.assertEqual(rc, 3, err)
        out = [json.loads(line) for line in (first, *out)]
        self.assertLess(len(out), len(ids))
        self.assertEqual(out, ids[:len(out)])
        [failure] = [json.loads(line) for line in err.splitlines() if line.startswith('{"prompt_id"')]
        self.assertEqual((failure["prompt_id"], failure["generated"]), ("question", len(out)))

    def fill(self, writer):
        """The pipe takes no byte more until somebody reads."""
        os.set_blocking(writer, False)
        for piece in (b"x" * 4096, b"x"):
            with suppress(BlockingIOError):
                while True:
                    os.write(writer, piece)
        os.set_blocking(writer, True)

    def ends_by_itself(self, driver):
        try:
            driver.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self.fail("stage 0 waits for its reader and keeps the model and the link")
        return driver.stderr.read()

    @unittest.skipIf(BUILT, "the built program waits for its reader as long as the product does")
    def test_a_reader_that_reads_nothing_ends_the_run(self):
        """Its pipe stays open and full throughout: the program ends by itself, and the next caller is answered."""
        self.node_serves()
        ask = [*self.node(0), *self.asking(self.question)]
        for stream in ("1", "0"):
            with self.subTest(stream=stream):
                reader, writer = os.pipe()
                self.addCleanup(os.close, reader)
                self.fill(writer)
                try:
                    driver = self.run_program(ask, stream=stream, stdout=writer, stall="2")
                finally:
                    os.close(writer)
                err = self.ends_by_itself(driver)
                self.assertEqual(driver.returncode, 3, err)
                self.assertIn("ragon-mac-stage: the caller read nothing for 2 s", err)
                rc, out, err = self.ends(self.run_program(ask, stream="1"))
                self.assertEqual(rc, 0, err)
                ids, digests, end = self.chats["question", "low"]
                self.assertEqual([json.loads(line) for line in out[:-1]], ids)
                self.assertEqual(self.answer(out[-1]), (ids, digests, end))

    @unittest.skipIf(BUILT, "the built program waits for its reader as long as the product does")
    def test_an_answer_that_fails_with_the_output_full_ends_the_run(self):
        """The next stage is lost while nobody reads: stage 0 says that the answer failed, and ends by itself."""
        self.node_serves()
        self.relays[1].delay = 0.12  # each way, so that tokens are still to come when the pipe is full
        reader, writer = os.pipe()
        self.addCleanup(os.close, reader)
        try:
            driver = self.run_program([*self.node(0), *self.asking(self.questions)], stream="1", stdout=writer, stall="6")
            self.assertTrue(os.read(reader, 32).strip().isdigit())
            self.fill(writer)
        finally:
            os.close(writer)
        time.sleep(0.8)
        self.running[1].kill()
        err = self.ends_by_itself(driver)
        self.assertEqual(driver.returncode, 3, err)
        [failure] = [json.loads(line) for line in err.splitlines() if line.startswith('{"prompt_id"')]
        self.assertEqual(failure["prompt_id"], "question")

    def test_a_failed_answers_record_of_any_size_reaches_its_reader(self):
        """Its prompt id alone is larger than the 8 MiB that may wait on stderr. The next stage is lost in the first of
        two answers, and without the stream it is still away for the second."""
        names = [c * (9 << 20) for c in "ab"]
        questions = self.root / "large.jsonl"
        questions.write_text("".join(json.dumps({"id": n, "messages": CHATS[0]["messages"]}) + "\n" for n in names))
        for stream, fail in (("1", names[:1]), ("0", names)):
            with self.subTest(stream=stream):
                self.end()
                self.node_serves()
                self.relays[1].after(20 * ROW, self.running[1].kill)
                ask = [*self.node(0), *self.asking(questions), "--up-wait", 3]
                rc, out, err = self.ends(self.run_program(ask, stream=stream))
                self.assertEqual((rc, out), (3, []))
                failed = [json.loads(line)["prompt_id"] for line in err.splitlines() if line.startswith("{")]
                self.assertTrue(failed == fail, f"{len(failed)} records on stderr, not {len(fail)}")
                self.assertEqual("stage 1 is still away" in err, stream == "0")
                self.assertNotIn("messages left out", err)

    def test_prompts_are_the_checkpoints_own_template(self):
        """Token for token its render, at both efforts; the answers equal one process over those tokens."""
        self.node_serves()
        file = self.root / "chats.jsonl"
        for effort in ("low", "high"):  # two runs of the node's answer gate share a file
            rc, out, err = self.ends(self.run_program([*self.node(0), *self.asking(self.questions, effort), "--out", file]))
            self.assertEqual((rc, out), (0, []), err)
        rows = {(row["prompt_id"], row["effort"]): row for row in map(json.loads, file.read_text().splitlines())}
        self.assertEqual({key: row["prompt_sha256"] for key, row in rows.items()},
                         {(name, effort): sha_of(ids) for name, effort, ids in self.asked})
        self.assertEqual({key: (row["ids"], row["digests"], row["end"]) for key, row in rows.items()}, self.chats)

    def test_answers_of_another_run_are_not_continued(self):
        self.node_serves()
        file = self.root / "kept.jsonl"
        ask = [*self.node(0), *self.asking(self.question), "--out", file]
        self.assertEqual(self.ends(self.run_program(ask))[:2], (0, []))
        kept = file.read_text()
        self.assertEqual(self.ends(self.run_program(ask))[:2], (0, []))  # answered already
        self.assertEqual(file.read_text(), kept)
        other = json.loads(kept)
        other["run"]["stop"] = [1]
        hashed = self.root / "hashed.jsonl"
        hashed.write_text(json.dumps(json.loads(self.question.read_text()) | {"render": {"low": {"ids_sha256": "0" * 64}}}) + "\n")
        for text, argv, message in (
            (json.dumps(other) + "\n", ask, "this run's [95]"),
            (kept, [*self.node(0), *self.asking(self.question, limit=MAX_NEW + 1), "--out", file], "answered with max_new"),
            ("", [*self.node(0), *self.asking(hashed), "--out", file], "r low"),
        ):
            with self.subTest(message=message):
                file.write_text(text)
                rc, out, err = self.ends(self.run_program(argv))
                self.assertEqual((rc, out), (5, []), err)
                self.assertIn(message, err)
                self.assertNotIn("loaded in", err)  # refused before the model loads
                self.assertEqual(file.read_text(), text)

    def test_every_option_of_the_list_and_no_other(self):
        """Refused by name before anything is opened, whatever the switch says; what is taken gets as far as the switch."""
        every, asks = OPTIONS["every_stage"], OPTIONS["stage_0_asks_one_of"]
        value = {"--stage-cuts": OPTIONS["stage_cuts"], "--listen": "7611", "--peer": "far:7611", "--up-wait": "9",
                 "--max-new": "8", "--efforts": "low,high", "--tokens": "1,2;3"}
        places = [(stage, place["needs"], place["takes"]) for stage, place in enumerate(OPTIONS["stages"]) if stage]
        places += [(0, [*OPTIONS["stages"][0]["needs"], ask, *more["needs"]], more["takes"]) for ask, more in asks.items()]
        words = {*every["needs"], *every["takes"], "--run", "--rows", "--weights", "--only", "--max-context", *asks}
        words |= {w for _, needs, takes in places for w in (*needs, *takes)}
        runs = []
        for stage, needs, takes in places:
            needs, takes = [*every["needs"], *needs], [*every["takes"], *takes]
            value |= {"--stage": str(stage), "--layers": OPTIONS["stages"][stage]["layers"]}

            def argv(options, value=dict(value)):
                return [x for option in options for x in (option, value.get(option, "/nonexistent"))]

            runs.append((75, "switched off", argv([*needs, *takes])))
            runs.append((75, "switched off", argv(needs)))
            for option in {*needs} - {"--stage"} - ({"--listen", "--peer"} if stage != 1 else set()):
                runs.append((64, "needs --", argv([n for n in needs if n != option])))
            for option in words - {*needs, *takes}:
                said = "--" if option in asks and not stage else option  # both ways to ask: one of them is named
                runs.append((64, f"stage {stage} of the chain takes no {said}", argv([*needs, option])))
            for option, wrong in (
                ("--layers", OPTIONS["stages"][(stage + 1) % 3]["layers"]), ("--layers", "0-47"), ("--stage-cuts", "16"),
                ("--stage-cuts", "15,32"), ("--stage-cuts", "16,32,40"), ("--up-wait", "0"),
                *((("--efforts", "medium"), ("--efforts", "low,low"), ("--max-new", "0")) if "--efforts" in takes else ()),
            ):
                runs.append((64, f"{option} ", argv([*needs, option], value | {option: wrong})))
        for code, message, arguments in runs:
            with self.subTest(message=message, arguments=" ".join(arguments)):
                proc = self.run_program(arguments, switch="0")
                out, err = proc.communicate(timeout=START_S)
                self.assertEqual((proc.returncode, out), (code, ""), err)
                self.assertIn(message, err)

    def test_delay_changes_no_token(self):
        for relay in self.relays.values():
            relay.delay = 0.02
        self.serve()
        rc, answers, err = self.ask()
        self.assertEqual(rc, 0, err)
        self.assertEqual(answers, self.whole)

    def test_a_middle_stage_waits_for_the_last_one(self):
        """It listens only once the last stage is there, so whoever reaches stage 1 reaches the whole chain."""
        middle = self.start(1, up_wait=1)
        said = self.listening(1, middle)
        self.assertEqual(middle.wait(timeout=START_S), 3, said)
        self.assertIn("stage 1: stage 2 is not there", said)
        self.assertNotIn("listening", said)

    def lose(self, hop, happens):
        """Ask, let `happens` run inside the second answer, and return the driver's end."""
        driver = self.start(0)
        first = driver.stdout.readline()
        self.assertEqual(self.answer(first), self.whole[0])
        # The second prompt's rows and two more steps: the loss falls between two tokens of its answer.
        self.relays[hop].after((len(PROMPTS[1]) + 2) * ROW, happens)
        out, err = driver.communicate(timeout=START_S)
        failures = [json.loads(line) for line in err.splitlines() if line.startswith('{"prompt_id"')]
        return driver.returncode, [self.answer(line) for line in out.splitlines()], failures

    def test_a_lost_middle_stage_ends_one_answer_and_comes_back(self):
        stages = self.serve()
        again = {}

        def kill():
            stages[1].send_signal(signal.SIGKILL)
            stages[1].wait(timeout=START_S)
            self.relays[1].port = None
            again[1] = self.start(1)
            threading.Thread(target=self.listening, args=(1, again[1]), daemon=True).start()

        rc, answers, failures = self.lose(1, kill)
        self.assertEqual(rc, 3)
        self.assertEqual([(f["prompt_id"], f["error"]) for f in failures], [("t1", "advisor_peer_lost")])
        self.assertLess(failures[0]["generated"], MAX_NEW)
        self.assertEqual(answers, [self.whole[2]])  # asked after the stage was back
        self.assertIsNone(stages[2].poll(), "the last stage outlives its neighbor")
        self.assertIsNone(again[1].poll())
        self.assertEqual(self.ask()[:2], (0, self.whole))  # a new driver finds the chain whole

    def test_a_middle_stage_lost_for_good_is_waited_for_once(self):
        """Inside the first of three answers. Stage 0 waits for it once; the last stage has served and takes another one."""
        last = self.start(2, up_wait=1)
        self.listening(2, last)
        middle = self.start(1)
        self.listening(1, middle)

        def kill():
            middle.send_signal(signal.SIGKILL)
            middle.wait(timeout=START_S)
            self.relays[1].port = None

        self.relays[1].after((len(PROMPTS[0]) + 2) * ROW, kill)
        rc, answers, err = self.ask(up_wait=3)
        self.assertEqual((rc, answers), (3, []), err)
        failed = [json.loads(line)["prompt_id"] for line in err.splitlines() if line.startswith('{"prompt_id"')]
        self.assertEqual(failed, ["t0", "t1", "t2"])
        self.assertEqual(err.count("stage 0: stage 1 is still away"), 1, err)
        self.assertIsNone(last.poll(), "the last stage ended after it had served")
        self.assertIn("stage 1 listening on port", self.listening(1, self.start(1)))
        self.assertEqual(self.ask()[:2], (0, self.whole))

    def with_norm(self, name, layer, widen=1):
        """The checkpoint with a tensor `name` of `layer`, `widen` times as wide as the one that has the row's width."""
        folder = self.root / f"{layer}-{name}"
        folder.mkdir()
        for file in self.ckpt.iterdir():
            if file.name not in ("model.safetensors", "model.safetensors.index.json"):
                (folder / file.name).symlink_to(file)
        data = (self.ckpt / "model.safetensors").read_bytes()
        start = 8 + struct.unpack("<Q", data[:8])[0]
        header, data = json.loads(data[8:start]), data[start:]
        at = f"model.language_model.layers.{layer}."
        begin, end = header[at + NORM]["data_offsets"]
        values = data[begin:end] * widen
        header[at + name] = {"dtype": "F32", "shape": [len(values) // 4], "data_offsets": [len(data), len(data) + len(values)]}
        text = json.dumps(header).encode()
        text += b" " * (-len(text) % 8)
        (folder / "model.safetensors").write_bytes(struct.pack("<Q", len(text)) + text + data + values)
        index = json.loads((self.ckpt / "model.safetensors.index.json").read_text())
        index["weight_map"][at + name] = "model.safetensors"
        (folder / "model.safetensors.index.json").write_text(json.dumps(index))
        return folder

    def test_the_rows_width_is_read_from_its_own_tensor(self):
        """Another tensor of the layer ends in the same words and stands before it."""
        ckpt = self.with_norm("another." + NORM, 16, widen=2)
        for stage in (2, 1):
            self.assertIn("listening on port", self.listening(stage, self.start(stage, ckpt=ckpt, up_wait=5)))
        self.assertEqual(self.ask(ckpt=ckpt)[:2], (0, self.whole))

    @unittest.skipIf(BUILT, "Metal refuses this tensor itself")
    def test_another_row_width_than_the_loaded_one_is_refused(self):
        last = self.start(2, ckpt=self.with_norm(NORM, 32, widen=2))
        said = self.listening(2, last)
        self.assertNotIn("listening on port", said, "it serves with another row width than it named")
        self.assertEqual(last.wait(timeout=START_S), 1, said)
        self.assertRegex(said, r"a row of the loaded model is (\d+) bytes, not the \d+ ")

    def test_silence_on_either_hop_ends_one_answer(self):
        for hop in (1, 2):
            with self.subTest(hop=hop):
                self.serve()
                relay = self.relays[hop]

                def stall(relay=relay):
                    relay.stalled.set()
                    threading.Timer(4, relay.stalled.clear).start()  # a link is dead after 3 s of silence

                rc, answers, failures = self.lose(hop, stall)
                self.assertEqual(rc, 3)
                self.assertEqual({f["error"] for f in failures}, {"advisor_peer_lost"})
                lost = [f["prompt_id"] for f in failures]
                if hop == 1:
                    self.assertEqual(lost, ["t1"])
                else:
                    # Stage 0 sees its own hop only: what it asks while the second is still away fails too, at once.
                    self.assertIn(lost, (["t1"], ["t1", "t2"]))
                self.assertEqual(answers, [] if "t2" in lost else [self.whole[2]])
                limit = time.monotonic() + START_S
                while (last := self.ask())[0] == 3 and time.monotonic() < limit:
                    self.assertIn("advisor_peer_lost", last[2])
                self.assertEqual(last[:2], (0, self.whole))  # the same stages answer again
                self.end()

    @unittest.skipIf(BUILT, "fault injection belongs to the CPU layers")
    def test_device_failure_ends_the_stage(self):
        for bad in (0, 1, 2):
            for unread in (False, True):
                with self.subTest(stage=bad, unread=unread):
                    read_fd, write_fd = os.pipe()
                    with os.fdopen(read_fd) as errors, os.fdopen(write_fd, "wb") as writer:
                        for stage in (2, 1, 0):
                            # Connect to the listener from this subcase. No relay or link interruption is needed.
                            peer = {} if stage == 2 else {"peer": f"127.0.0.1:{self.relays[stage + 1].port}"}
                            args = self.arguments(stage, **peer)
                            if not stage and unread:
                                self.fill(writer.fileno())  # both peers are ready, and no question has run yet
                            if stage == bad:
                                failed = self.run_program(args, stderr=writer, failure="device", stall="2")
                                if stage:
                                    self.assertIn("listening on port", self.listening(stage, failed, errors))
                            else:
                                proc = self.run_program(args)
                                if stage:
                                    self.assertIn("listening on port", self.listening(stage, proc))
                        writer.close()
                        try:
                            self.assertEqual(failed.wait(timeout=12), 2)
                            if not unread:
                                self.assertIn("metal: command buffer: fixture failure", errors.read().splitlines())
                        finally:
                            self.end()

    @unittest.skipIf(BUILT, "fault injection belongs to the CPU layers")
    def test_run_exception_loses_only_one_answer(self):
        for bad in (0, 1, 2):
            with self.subTest(stage=bad):
                for stage in (2, 1, 0):
                    proc = self.run_program(self.arguments(stage), failure="answer" if stage == bad else None)
                    if stage:
                        self.assertIn("listening on port", self.listening(stage, proc))
                code, lines, err = self.ends(proc)
                self.assertEqual(code, 3, err)
                self.assertEqual([self.answer(line) for line in lines], self.whole[1:])
                [failure] = [json.loads(line) for line in err.splitlines() if line.startswith('{"prompt_id"')]
                self.assertEqual((failure["prompt_id"], failure["error"]), ("t0", "protocol_error"))
                self.assertIn("the GPU stopped", str(failure))
                self.end()

    def taken(self, stage, **changes):
        """(port, what it said) of a stage told to listen on a port that another program holds."""
        listen = changes.pop("listen", "127.0.0.1:{}")
        with ports.held(ports.holder_of(listen)) as port:
            proc = self.start(stage, listen=listen.format(port), **changes)
            code, out, err = self.ends(proc)
        self.assertEqual((code, out), (1, []), err)
        self.assertRegex(err, f"cannot listen on .* port {port}: .")
        self.assertNotIn("listening on port", err)
        return port, err

    def test_a_taken_port_ends_the_stage(self):
        self.listening(2, self.start(2))
        for stage in (2, 1):
            for listen in ("127.0.0.1:{}", "{}"):
                with self.subTest(stage=stage, listen=listen):
                    self.taken(stage, listen=listen)

    def test_a_taken_port_is_refused_with_what_to_do(self):
        self.assertRegex(self.taken(2)[1], ports.REMEDY)

    def test_a_taken_port_is_refused_before_the_load(self):
        self.assertNotIn(" loaded in ", self.taken(2)[1])

    def test_a_number_that_is_no_port_is_refused(self):
        for stage, option in ((2, "listen"), (0, "peer")):
            for port in ("65536", "70000", "-1", "80x", ""):
                with self.subTest(option=option, port=port):
                    self.refused(stage, 64, f"--{option} takes an address with a port", **{option: f"127.0.0.1:{port}"})

    def test_no_free_port_ends_the_stage(self):
        argv = ports.one_port([BUILT or FIXTURE, *self.arguments(2)])
        if not argv:
            self.skipTest("this system gives a test no network of its own")
        code, _, said = ports.run(argv, {**os.environ, SWITCH: "1"}, START_S, "listening on port")
        self.assertEqual(code, 1, said)
        self.assertIn("cannot listen on 127.0.0.1 port 0: ", said)

    def test_a_chain_without_its_middle_ends(self):
        """Stage 0 gives up after its wait. The last stage has loaded and listens, and nobody will dial it."""
        last = self.start(2, up_wait=1)
        self.assertIn("stage 2 listening on port", self.listening(2, last))
        deadline = time.monotonic() + 6
        self.taken(1)
        code, answers, err = self.ends(self.start(0, up_wait=1))
        self.assertEqual((code, answers), (3, []), err)
        self.assertIn("stage 0: stage 1 is not there", err)
        try:
            code = last.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            self.fail("the last stage is still there, with its model loaded, six times the start-up wait later")
        self.assertGreater(code, 0)

    @unittest.skipIf(BUILT, "the CPU fixture controls when the middle stage finishes loading")
    def test_last_stage_accepts_a_slow_loading_middle(self):
        with tempfile.TemporaryDirectory() as folder:  # before the last stage: on a busy disk it alone can take the second
            last = self.start(2, up_wait=1)
            self.assertIn("stage 2 listening on port", self.listening(2, last))
            loaded, go = Path(folder) / "loading", Path(folder) / "continue"
            middle = self.run_program(self.arguments(1), load_gate=(loaded, go))
            ports.wait_loaded(middle, loaded)
            with self.assertRaises(subprocess.TimeoutExpired, msg="the last stage ended during the middle stage's load"):
                last.wait(timeout=7)
            go.touch()
            self.assertIn("stage 1 listening on port", self.listening(1, middle))
        rc, answers, err = self.ask()
        self.assertEqual((rc, answers), (0, self.whole), err)

    def test_an_active_last_stage_outlives_the_startup_wait(self):
        last = self.start(2, up_wait=1)
        self.assertIn("stage 2 listening on port", self.listening(2, last))
        self.assertIn("stage 1 listening on port", self.listening(1, self.start(1)))
        self.relays[2].delay = 0.08
        driver = self.run_program(self.arguments(0), stream="1")
        first = driver.stdout.readline()
        self.assertEqual(json.loads(first), self.whole[0][0][0])
        with self.assertRaises(subprocess.TimeoutExpired, msg="the stage ended while generating"):
            last.wait(timeout=1.5)
        self.assertIsNone(driver.poll(), "the fixture must still be generating after the startup wait")
        rc, lines, err = self.ends(driver)
        self.assertEqual(rc, 0, err)
        expected = [entry for answer in self.whole for entry in [*answer[0], answer]]
        observed = [self.answer(line) if line.startswith("{") else json.loads(line) for line in (first, *lines)]
        self.assertEqual(observed, expected)
        self.assertIsNone(last.poll())

    def test_a_stage_ends_clean(self):
        stages = self.serve()
        port = self.relays[1].port
        for stage in (1, 2):
            stages[stage].send_signal(signal.SIGTERM)
            self.assertEqual(stages[stage].wait(timeout=START_S), -signal.SIGTERM)
        again = self.start(2)
        self.listening(2, again)
        middle = self.start(1, listen=f"127.0.0.1:{port}")
        self.assertIn(f"stage 1 listening on port {port}", self.listening(1, middle))
        self.assertEqual(self.ask()[:2], (0, self.whole))

    def test_switched_off_nothing_is_opened(self):
        for switch in (None, "0", "true"):
            for stage in range(3):
                # Neither the keys nor the checkpoint are there: it stops before it looks.
                self.refused(stage, 75, "switched off", switch=switch, ckpt="/nonexistent", link_key="/nonexistent")

    def test_wrong_places_are_refused(self):
        cases = [
            (0, "takes no --listen", {"listen": "127.0.0.1:0"}),
            (0, "takes no --next-link-peers", {"next_link_peers": "x"}),
            (0, "needs --peer", {"peer": None, "listen": "127.0.0.1:0"}),
            (1, "needs --next-link-peers", {"next_link_peers": None}),
            (1, "needs --peer", {"peer": None}),
            (1, "takes no --tokens", {"tokens": "1"}),
            (2, "takes no --peer", {"peer": "127.0.0.1:1"}),
            (2, "needs --link-key", {"link_key": None}),
            (2, "takes no --run", {"run": "5"}),
            (0, "--stage is 0, 1 or 2", {"stage": 3}),
            (0, "--max-new takes a whole number above 0", {"max_new": 0}),
            (0, "--tokens takes IDS", {"tokens": "1,x"}),
            (0, "with commas between, not 4294967296", {"tokens": "4294967295,4294967296"}),
            (0, "with commas between, not 4294967297", {"tokens": "1;4294967297"}),
            (0, "with commas between, not 1" + "0" * 24, {"tokens": "1" + "0" * 24}),
            (0, "--tokens has a prompt without ids: ,", {"tokens": "1;,;2"}),
            (0, "--tokens names no prompt", {"tokens": ";"}),
            (0, "needs --tokens or --prompts", {"tokens": None}),
            (1, "stage 1 of the chain holds layers 16-31, not --layers 0-23", {"layers": "0-23"}),
            (2, "the chain is cut at 16,32, not --stage-cuts 24", {"stage_cuts": "24"}),
            (0, "--peer takes HOST:PORT", {"peer": "7611"}),
            (1, "--listen takes an address with a port", {"listen": "127.0.0.1:70000"}),
        ]
        for stage, message, changes in cases:
            with self.subTest(message=message, stage=stage):
                self.refused(stage, 64, message, **changes)

    def test_a_stranger_and_another_model_are_not_let_in(self):
        self.serve()
        err = self.refused(0, 3, "stage 1 is not there", link_key=self.keys[3], up_wait=2)
        self.assertNotIn("Traceback", err)
        other = self.root / "other"
        if not other.exists():
            other.mkdir()
            for file in self.ckpt.iterdir():
                if file.name != "config.json":
                    (other / file.name).symlink_to(file)
            (other / "config.json").write_text((self.ckpt / "config.json").read_text() + "\n")
        self.refused(0, 3, "pair_version_mismatch", ckpt=other, up_wait=2)
        self.assertEqual(self.ask()[:2], (0, self.whole))


if __name__ == "__main__":
    unittest.main(verbosity=2)
