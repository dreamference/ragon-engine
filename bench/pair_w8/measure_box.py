"""Measure one half of a pair under the established Spark service guard."""
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import rec
import spark_box as guard

HERE = Path(__file__).resolve().parent
# Counterbalance the starting arm across repetitions while keeping each load fresh.
FORMS = {"B16": ("base", "bf16", 3), "B8": ("base", "w8", 3),
         "D8": ("head", "w8", 3), "D16": ("head", "bf16", 3),
         "plain": ("base", "w8", 0)}
ORDERS = (("B16", "B8", "D8", "D16"), ("B8", "D16", "B16", "D8"),
          ("D16", "D8", "B16", "B8"))
ARMS = {f"{arm}-{i}": FORMS[arm] for i, order in enumerate(ORDERS, 1) for arm in order}
ARMS["plain"] = FORMS["plain"]
# Exact-model StageStart::plan plus the native 10 GiB admission reserve, whole MiB.
MINIMUM = {("bf16", 3): (104259, 110383), ("w8", 3): (101153, 107519),
           ("w8", 0): (100919, 101654)}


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
    return [time.monotonic(), free, own, rss, others, devices is not None]


class Measure(guard.Worker):
    def order(self, word):
        if word.startswith("preflight "):
            self.tag = word.split()[1]
            cfg = Path(self.box["ckpt"])
            if not (cfg / "config.json").is_file() or not (HERE / "keys/peers").is_file():
                return "missing checkpoint or pinned peer"
            if self.program or (not self.stage and (HERE / f"{self.tag}.jsonl").exists()):
                return "prior arm is still active or its answers already exist"
            role, form, depth = ARMS[self.tag]
            needed = MINIMUM[form, depth][self.stage]
            end = min(self.stop_at, time.monotonic() + self.facts["memory_s"])
            free = guard.available_mb()
            while free < needed and time.monotonic() < end:
                time.sleep(1)
                free = guard.available_mb()
            self.question_at = time.monotonic()
            self.tell(arm=self.tag, free_mib=free, minimum_mib=needed, state="admission")
            if free < needed:
                self.tell(state="checked", arm=self.tag, refusal=f"available {free} MiB below {needed} MiB")
                return ""
            self.tell(state="checked")
            return ""
        if word.startswith("arm "):
            self.tag = word.split()[1]
            role, form, draft = ARMS[self.tag]
            self.output = HERE / f"{self.tag}.jsonl"
            if self.program or (not self.stage and self.output.exists()):
                return "arm already active or answers already present"
            self.gpu = rec.Gpu()
            self.last_sample = 0
            self.memory = (HERE / f"{self.tag}.{self.stage}.mem").open("x", buffering=1)
            self.log = (HERE / f"{self.tag}.{self.stage}.log").open("x", buffering=1)
            self.cmd = self.command_for(role, form, draft)
            if not self.stage:
                self.answers = self.output.open("x", buffering=1)
                self.arrivals = (HERE / f"{self.tag}.stream").open("x", buffering=1)
                self.arrivals.write(json.dumps([self.question_at, "start"]) + "\n")
            if self.stage:
                return super().start()
            left = self.stop_at - time.monotonic()
            if left <= self.facts["load_s"] + self.facts["last_question_s"]:
                return "no time left for a question"
            self.program = subprocess.Popen(self.cmd, cwd=HERE, stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, process_group=self.group,
                preexec_fn=guard.with_the_worker(left + guard.LATE_S))
            self.stream_error = ""
            self.reader = threading.Thread(target=self.read_answers, daemon=True)
            self.reader.start()
            self.tell(state="started")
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
            if not self.stage:
                self.arrivals.close()
                self.answers.close()
            self.tell(state="unloaded")
            return ""
        return super().order(word)

    def command_for(self, role, form, draft):
        cmd = [str(HERE / role), "--ckpt", self.box["ckpt"], "--stage", str(self.stage),
               "--layers", guard.LAYERS[self.stage], "--link-key", str(HERE / "keys/own"),
               "--link-peers", str(HERE / "keys/peers"), "--weights", form,
               "--max-context", "65536", "--max-chunk", "512", "--draft", str(draft)]
        if self.stage:
            return cmd + ["--listen", self.address.rsplit(":", 1)[1]]
        os.environ["RAGON_ADVISOR_STREAM_IDS"] = "1"
        return [*cmd, "--peer", self.address, "--up-wait", "40",
                "--tokenizer", str(HERE / "tokenizer.json"), "--prompts", str(HERE / "items.jsonl"),
                "--efforts", "high", "--max-new", "512"]

    def command(self, seconds):
        return self.cmd

    def over(self):
        if self.program and time.monotonic() - self.last_sample >= 0.75:
            point = sample(self.program.pid, self.gpu)
            self.memory.write(json.dumps(point) + "\n")
            self.last_sample = point[0]
        return super().over()

    def read_answers(self):
        try:
            with self.program.stdout as stream:
                for raw in stream:
                    now = time.monotonic()
                    line = raw.decode().strip()
                    if line.isdecimal():
                        self.arrivals.write(json.dumps([now, int(line)]) + "\n")
                    else:
                        row = json.loads(line)
                        self.answers.write(line + "\n")
                        self.arrivals.write(json.dumps([now, row["prompt_id"]]) + "\n")
        except (OSError, KeyError, ValueError) as err:
            self.stream_error = str(err)

    def said(self, line):
        self.log.write(line + "\n")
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
        self.reader.join(timeout=5)
        if self.reader.is_alive() or self.stream_error:
            return f"stream reader failed: {self.stream_error}"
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
