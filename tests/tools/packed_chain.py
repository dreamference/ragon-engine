"""Run the two packed halves as a chain on small packs: against the reference, over the link, and through a loss.

packed_chain.py PROBE SSH_KEYGEN    everything on this machine
packed_chain.py --packs DIR         only write the two packs, the jobs and their pins, for a run over two machines
"""

import hashlib
import json
import random
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import ports
from packed_fixture import half
from packed_half import COMMITTED, TOKENS

RNG = random.Random(208)
# Prompts of 1, 5 and 26 tokens: less than a chunk of five, one, and more than five. The last fills the context of 64.
JOBS = [
    {"id": f"p{n}", "tokens": (TOKENS + RNG.choices(range(64), k=26))[:n], "max_new": new}
    for n, new in ((1, 12), (5, 20), (26, 24), (40, 24))
]  # fmt: skip


def packs(root):
    pins = []
    for stage in (0, 1):
        pack = root / f"pack{stage}"
        pack.mkdir()
        pins.append(half(pack, stage, 16))
    (root / "jobs.jsonl").write_text(lines(JOBS))
    (root / "pins.json").write_text(json.dumps(pins))
    return pins


def lines(jobs):
    return "".join(json.dumps(j) + "\n" for j in jobs)


def answers(text):
    return {a["id"]: a for a in map(json.loads, text.splitlines())}


def same(got, want):
    """The tokens, and the digest of every row of logits they were picked from."""
    return all(got[k] == want[k] for k in ("ids", "digests", "end"))


class Chain:
    def __init__(self, probe, keygen, root):
        self.probe, self.root, self.pins = probe, root, packs(root)
        self.started = []
        for name in ("a", "b"):
            subprocess.run([keygen, "-q", "-t", "ed25519", "-N", "", "-C", name, "-f", root / name], check=True)  # fmt: skip

    def end(self):
        for process in self.started:
            process.kill()
            process.wait()

    def run(self, *args, jobs=()):
        return subprocess.run([self.probe, *args], input=lines(jobs), capture_output=True, text=True, check=False, timeout=30)  # fmt: skip

    def single(self, jobs):
        done = self.run("single", self.root / "pack0", self.pins[0], self.root / "pack1", self.pins[1], jobs=jobs)  # fmt: skip
        assert done.returncode == 0, done
        return answers(done.stdout)

    def serve(self, port=0, *dies):
        stage = subprocess.Popen(
            [self.probe, "serve", self.root / "pack1", self.pins[1], f"127.0.0.1:{port}", self.root / "b", self.root / "a.pub", *dies],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
        )  # fmt: skip
        self.started.append(stage)
        listening = json.loads(stage.stdout.readline())
        assert listening["state"] == "listening", listening
        return stage, listening["port"]

    def drive(self, port):
        front = subprocess.Popen(
            [self.probe, "drive", self.root / "pack0", self.pins[0], f"127.0.0.1:{port}", self.root / "a", self.root / "b.pub"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
        )  # fmt: skip
        self.started.append(front)
        return Front(front)


class Front:
    """Stage 0's lines: its answers, and the last state of the link."""

    def __init__(self, process):
        self.process, self.state = process, None

    def line(self):
        said = json.loads(self.process.stdout.readline())
        self.state = said.get("state", self.state)
        return said

    def ask(self, job):
        return self.tell(json.dumps(job).encode())

    def tell(self, line):
        self.process.stdin.buffer.write(line + b"\n")
        self.process.stdin.flush()
        while "state" in (said := self.line()):
            pass
        return said

    def wait(self, state):
        while self.state != state:
            self.line()


def cancellation(chain, case):
    job = JOBS[2] | {"id": -1 if case == "integer" else 7}
    after = JOBS[0]
    queued = JOBS[1] | {"id": "7"}
    args = ["single", chain.root / "pack0", chain.pins[0], chain.root / "pack1", chain.pins[1]]
    want = chain.single([job, after])
    if case == "linkwait":
        front = chain.drive(ports.free())
        try:
            front.wait("down")
            # The bad-job reply confirms admission of the preceding job. Give it time to enter the 30 s link wait.
            assert front.tell(lines([job, {}]).rstrip().encode())["error"] == "bad_job"
            time.sleep(1)
            tail, _ = front.process.communicate(lines([{"cancel": 7}]), timeout=5)
            replies = [a for a in map(json.loads, tail.splitlines()) if "state" not in a]
            assert front.process.returncode == 0 and replies == [{"id": 7, "error": "cancelled", "why": "cancelled"}], replies
        finally:
            front.process.kill()
            front.process.wait()
        return
    if case == "room":
        # A drained burst gives its room back: the next queued job fits, so the cancels behind it are read at once.
        stage, port = chain.serve()
        front = chain.drive(port)
        try:
            burst = [after | {"id": i} for i in range(40)]
            front.process.stdin.write(lines(burst))
            front.process.stdin.flush()
            replies = []
            while len(replies) < len(burst):
                if "state" not in (said := front.line()):
                    replies.append(said)
            assert all(same(a, want[after["id"]]) for a in replies), replies
            stage.kill()
            front.wait("down")
            # Nobody answers the link for 30 s, so only a cancel can end these two in time.
            tail, _ = front.process.communicate(lines([job, queued, {"cancel": 7}, {"cancel": "7"}]), timeout=5)
            replies = [a for a in map(json.loads, tail.splitlines()) if "state" not in a]
            assert [(a["id"], a["error"]) for a in replies] == [(7, "cancelled"), ("7", "cancelled")], replies
        finally:
            for process in (front.process, stage):
                process.kill()
                process.wait()
        return
    if case.startswith("link-"):
        stage, port = chain.serve()
        try:
            case = case.removeprefix("link-")
            args = ["drive", chain.root / "pack0", chain.pins[0], f"127.0.0.1:{port}", chain.root / "a", chain.root / "b.pub"]
            step = 8 if case == "decode" else 2
            done = chain.run(*args, str(step), jobs=[job, {"cancel": 7}, after])
            replies = [a for a in map(json.loads, done.stdout.splitlines()) if "state" not in a]
            assert done.returncode == 0 and f"sessions=2 first_runs={step}\n" in done.stderr, done
            assert len(replies) == 2 and replies[0] == {"id": 7, "error": "cancelled", "why": "cancelled"}, replies
            assert replies[1]["id"] == after["id"] and same(replies[1], want[after["id"]]), replies
        finally:
            stage.stdin.close()
            assert stage.wait(timeout=10) == 0
        return
    step = 8 if case == "decode" else 2  # 26 prompt tokens in six chunks
    if case == "finished":
        with subprocess.Popen([chain.probe, *args], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as front:
            front.stdin.write(lines([job]))
            front.stdin.flush()
            assert same(json.loads(front.stdout.readline()), want[7])
            tail, _ = front.communicate(lines([{"cancel": 7}, job]), timeout=10)
            replies = list(map(json.loads, tail.splitlines()))
            assert front.returncode == 0 and len(replies) == 1 and same(replies[0], want[7]), replies
        return
    if case in ("burst", "pressure"):
        if case == "burst":
            jobs = [after | {"id": f"b{i}"} for i in range(40)]
            controls = []
        else:
            # Legal lines can each occupy the entire waiting budget. The trailing cancel arrives after job 0 ends.
            jobs = [after | {"id": i, "padding": "x" * 4000} for i in range(3)]
            controls = [{"cancel": 0}]
        done = chain.run(*args, jobs=[*jobs, *controls])
        replies = list(map(json.loads, done.stdout.splitlines()))
        assert done.returncode == 0 and [a["id"] for a in replies] == [j["id"] for j in jobs], replies
        assert all("ids" in a and same(a, want[after["id"]]) for a in replies), replies
        return
    tail = {
        "prompt": [{"cancel": 7}, after],
        "decode": [{"cancel": 7}, after],
        "queued": [queued, queued, {"cancel": "7"}, {"cancel": "unknown"}, after],
        "malformed": [{"cancel": [7]}, after],
        "oversize": ["x" * 4097, after],
        "integer": [{"cancel": 2**64 - 1}, after],
        "eof": [],
    }[case]
    done = chain.run(*args, str(step), jobs=[job, *tail])
    assert done.returncode == 0, done
    replies = list(map(json.loads, done.stdout.splitlines()))
    stopped = [a for a in replies if a.get("error") == "cancelled"]
    expected = {"prompt": [7], "decode": [7], "queued": ["7", "7"]}.get(case, [])
    assert [a["id"] for a in stopped] == expected, replies
    assert all(set(a) == {"id", "error", "why"} and a["why"] for a in stopped), stopped
    completed = [a for a in replies if "ids" in a]
    ids = ([job["id"]] if not expected or case == "queued" else []) + ([after["id"]] if tail else [])
    assert [a["id"] for a in completed] == ids and all(same(a, want[a["id"]]) for a in completed), replies
    bad = [a for a in replies if a.get("error") == "bad_job"]
    assert len(bad) == int(case in ("malformed", "oversize")), replies
    assert all(a["id"] is None and a["why"] for a in bad), bad
    assert len(replies) == len(stopped) + len(completed) + len(bad), replies
    assert f"sessions={1 + bool(tail)} " in done.stderr, done.stderr
    if case in ("prompt", "decode"):
        assert f"first_runs={step}\n" in done.stderr, done.stderr


CANCEL_CASES = ("prompt", "decode", "queued", "malformed", "oversize", "eof", "finished", "integer", "burst", "pressure", "room", "linkwait", "link-prompt", "link-decode")


def over_the_link(chain):
    want = chain.single(JOBS)
    assert [len(want[j["id"]]["ids"]) for j in JOBS] == [j["max_new"] for j in JOBS], want
    words = [{"role": "user", "content": "x" * t} for t in JOBS[1]["tokens"]]
    chat = chain.single([{"id": "chat", "messages": words, "max_new": 20}])["chat"]
    assert chat["ids"] == want["p5"]["ids"] and chat["text"] == "20 tokens", chat
    assert len({t for a in want.values() for t in a["ids"]}) > 8, "the answers show nothing"
    stage, port = chain.serve()
    # The first driver goes away between two answers. The second finds the one conversation free.
    for jobs in (JOBS[:2], JOBS):
        driver = chain.drive(port)
        got = {j["id"]: driver.ask(j) for j in jobs}
        bad = driver.ask({"id": "bad", "tokens": [64], "max_new": 1})
        assert bad["error"] == "bad_job" and "vocabulary" in bad["why"], bad
        chat = driver.ask({"id": 7, "messages": [], "max_new": 1})
        assert chat["id"] == 7 and "without a tokenizer" in chat["why"], chat
        for line in (b"", b"{", b"[1]", b'"\xff"', b'{"tokens":[1],"max_new":1}', b'{"id":null,"tokens":[1],"max_new":1}'):  # fmt: skip
            refused = driver.tell(line)
            assert (refused["id"], refused["error"]) == (None, "bad_job"), (line, refused)
        # A line has 64 bytes for each of the 64 tokens; a prompt past them is refused before any of it runs.
        full = json.dumps({"id": "full", "tokens": [1] * 64, "max_new": 1}).encode()
        assert len(driver.tell(full.ljust(4096))["ids"]) == 1
        wide = driver.tell(full.ljust(4097))
        assert wide["id"] is None and "longer than 4096 bytes" in wide["why"], wide
        past = driver.ask({"id": "past", "tokens": [1] * 65, "max_new": 1})
        assert past["error"] == "bad_job" and "context" in past["why"], past
        long = driver.ask(JOBS[3] | {"id": "long", "max_new": 30})
        assert "context" in long.get("why", ""), long
        assert all(same(got[j["id"]], want[j["id"]]) for j in jobs), (got, want)
        driver.process.kill()
        driver.process.wait()
    stage.stdin.close()
    assert stage.wait() == 0, "closing its input does not end stage 1"
    return "the chain gives the single process's tokens and digests, for two drivers in turn"


def stage_lost(chain):
    """Stage 1 dies inside a prompt and inside the decode steps; the same driver goes on with the one that follows."""
    want = chain.single(JOBS)
    job = JOBS[2]
    prompt_runs = -(-len(job["tokens"]) // 5)
    stage, port = chain.serve(0, str(prompt_runs - 2))
    driver = chain.drive(port)
    for dies in (str(prompt_runs + 9), None):
        driver.wait("up")
        lost = driver.ask(job)
        assert "ids" not in lost and lost["error"] == "advisor_peer_lost", lost
        assert stage.wait() == 9
        driver.wait("down")
        stage, _ = chain.serve(port, *([dies] if dies else []))
    after = driver.ask(job)
    assert same(after, want[job["id"]]), (after, want)
    driver.wait("up")
    driver.process.stdin.close()
    assert driver.process.wait() == 0
    stage.kill()
    stage.wait()
    return "a stage lost in the prompt and in the decode steps fails that answer only; the next is right, and the link's state is said each time"


def port_taken(chain):
    """Stage 1's port belongs to another program: it ends, names the port, and does not say that it listens."""
    with ports.held() as port:
        serve = [chain.probe, "serve", chain.root / "pack1", chain.pins[1], f"127.0.0.1:{port}", chain.root / "b", chain.root / "a.pub"]  # fmt: skip
        code, _, said = ports.run(serve, None, 20, "listening")
        assert code == 1 and f"cannot listen on 127.0.0.1 port {port}: " in said, (code, said)
    return "a stage whose port is taken ends and names it"


def references(chain):
    with zipfile.ZipFile(COMMITTED) as archive:
        archive.extractall(chain.root / "references")
    said = []
    for stage, name in enumerate(("front", "back")):
        reference = chain.root / "references" / name
        digest = hashlib.sha256((reference / "reference.json").read_bytes()).hexdigest()
        done = chain.run("rows", chain.root / f"pack{stage}", str(stage), chain.pins[stage], reference, digest)  # fmt: skip
        assert done.returncode == 0, (name, done.stderr)
        said.append(f"{name}: {done.stdout.strip()}")
    return "; ".join(said)


def main():
    if sys.argv[1] == "--packs":
        packs(Path(sys.argv[2]))
        return
    probe, keygen = sys.argv[1:3]
    with tempfile.TemporaryDirectory() as tmp:
        chain = Chain(probe, keygen, Path(tmp))
        for case in (sys.argv[3:] or CANCEL_CASES):
            cancellation(chain, case)
            print(f"{case} pass")
        if sys.argv[3:]:
            return
        # A stage that says nothing more is ended, so that the test fails and does not wait.
        silent = threading.Timer(30, chain.end)
        silent.start()
        try:
            with ThreadPoolExecutor() as pool:
                for said in pool.map(lambda case: case(chain), (references, over_the_link, stage_lost, port_taken)):
                    print(said)
        finally:
            silent.cancel()
            chain.end()


if __name__ == "__main__":
    main()
