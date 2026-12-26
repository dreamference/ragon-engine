"""Measure one half of a pair under the established Spark service guard."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import rec
import spark_box as guard

HERE = Path(__file__).resolve().parent
# Each arm starts a fresh process. The two base repetitions bracket the timed series.
ARMS = {
    "plain_base": ("base", 1, 0), "plain_one": ("head", 1, 0),
    "base_first": ("base", 1, 3), "one": ("head", 1, 3),
    "two": ("head", 2, 3), "four": ("head", 4, 3), "base_last": ("base", 1, 3),
}


def sample(pid, gpu):
    free = guard.available_mb()
    devices = gpu.read()
    own = next((mb for proc, mb in devices or [] if proc == pid), None)
    others = [proc for proc, _ in devices or [] if proc != pid]
    rss = None
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("RssAnon:"):
                rss = int(line.split()[1])
    except FileNotFoundError:
        pass
    return [time.monotonic(), free, own, rss, others]


class Measure(guard.Worker):
    def order(self, word):
        if word.startswith("preflight "):
            self.tag = word.split()[1]
            cfg = Path(self.box["ckpt"])
            if not (cfg / "config.json").is_file() or not (HERE / "keys/peers").is_file():
                return "missing checkpoint or pinned peer"
            if self.program or (not self.stage and (HERE / f"{self.tag}.jsonl").exists()):
                return "prior arm is still active or its answers already exist"
            self.tell(state="checked")
            return ""
        if word.startswith("arm "):
            self.tag = word.split()[1]
            role, width, draft = ARMS[self.tag]
            self.output = HERE / f"{self.tag}.jsonl"
            if self.program or (not self.stage and self.output.exists()):
                return "arm already active or answers already present"
            self.gpu = rec.Gpu()
            self.last_sample = 0
            self.memory = (HERE / f"{self.tag}.{self.stage}.mem").open("x", buffering=1)
            self.log = (HERE / f"{self.tag}.{self.stage}.log").open("x", buffering=1)
            self.cmd = self.command_for(role, width, draft)
            os.environ["RAGON_ADVISOR_BATCHING"] = "1" if width > 1 else "0"
            return super().start()
        if word == "excess":
            if self.tag != "four" or not self.program or self.program.poll() is not None:
                return "no active four-place stage for the excess-place probe"
            excess = self.cmd.copy()
            excess[excess.index("--conversations") + 1] = "5"
            if "--out" in excess:
                excess[excess.index("--out") + 1] = str(HERE / "excess.jsonl")
            probe = subprocess.run(excess, cwd=HERE, capture_output=True, timeout=30,
                                   process_group=self.group, preexec_fn=guard.with_the_worker(30))
            message = probe.stderr.decode(errors="replace").strip()
            self.tell(refusal=message, rc=probe.returncode)
            if (probe.returncode != 64 or "--conversations" not in message or "5" not in message
                    or self.program.poll() is not None):
                return "one excess place was not refused while the valid stage stayed alive"
            self.tell(state="refused")
            return ""
        if word == "unload":
            if self.program:
                self.memory.write(json.dumps(sample(self.program.pid, self.gpu)) + "\n")
                self.program.terminate()
                try:
                    self.program.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    self.program.kill()
                    self.program.wait()
                self.program.stderr.close()
                self.program = None
            self.memory.close()
            self.log.close()
            self.tell(state="unloaded")
            return ""
        return super().order(word)

    def command_for(self, role, width, draft):
        cmd = [str(HERE / role), "--ckpt", self.box["ckpt"], "--stage", str(self.stage),
               "--layers", guard.LAYERS[self.stage], "--link-key", str(HERE / "keys/own"),
               "--link-peers", str(HERE / "keys/peers"), "--weights", "bf16",
               "--max-context", "65536", "--max-chunk", "512", "--draft", str(draft)]
        if draft:
            cmd.extend(["--reuse-mb", str(704 if self.stage else 1040)])
        if role == "head":
            cmd.extend(["--conversations", str(width)])
        if self.stage:
            return cmd + ["--listen", self.address.rsplit(":", 1)[1]]
        return cmd + ["--peer", self.address, "--up-wait", "40", "--tokenizer", str(HERE / "tokenizer.json"),
                      "--prompts", str(HERE / "items.jsonl"), "--efforts", "high", "--max-new", "128",
                      "--out", str(self.output)]

    def command(self, seconds):
        return self.cmd

    def over(self):
        if self.program and time.monotonic() - self.last_sample >= 0.75:
            point = sample(self.program.pid, self.gpu)
            self.memory.write(json.dumps(point) + "\n")
            self.last_sample = point[0]
        return super().over()

    def said(self, line):
        self.log.write(line + "\n")
        if line.startswith("stop set:") and self.tag == "four":
            self.tell(state="writing")
        if "listening on port" in line:
            self.tell(state="listening")
        if " loaded in " in line or " plans " in line or "stop set:" in line or guard.ANSWERED.match(line):
            self.tell(event=line, arm=self.tag, monotonic=time.monotonic())
        return ""

    def listen(self):
        why = super().listen()
        if why != "exit" or self.stage:
            return why
        self.memory.write(json.dumps(sample(self.program.pid, self.gpu)) + "\n")
        status = self.program.returncode
        self.program.stderr.close()
        self.program = None
        self.tell(state="finished", rc=status, arm=self.tag)
        return "" if status == 0 else f"{self.tag} exited {status}"


if __name__ == "__main__":
    guard.Worker = Measure
    # The independent recovery owner re-execs this entry point.
    guard.__file__ = __file__
    sys.exit(guard.main(sys.argv[1:]))
