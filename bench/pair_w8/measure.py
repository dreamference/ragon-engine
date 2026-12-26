"""One booking, both service guards, fresh stage processes for each measurement."""
import argparse
import json
import queue
import signal
import subprocess
import sys
import time
from pathlib import Path

from measure_box import ARMS
from spark import Line, SSH

HERE = Path(__file__).resolve().parent


class Run:
    def __init__(self, directory, until, local):
        self.directory = directory
        self.until = until
        self.local = local
        self.boxes = json.loads((HERE / "spark.json").read_text())["boxes"]
        self.facts = json.loads((HERE / "kit.json").read_text())["spark"]
        self.queue = queue.Queue()
        self.lines = {}
        self.restored = {}
        self.refusals = {}
        self.events = (directory / "events.jsonl").open("x", buffering=1)

    def words(self, stage, *args):
        box = self.boxes[stage]
        python = box.get("python", "python3")
        cmd = [python, str(Path(box["folder"]) / "measure_box.py"), *args]
        return cmd if self.local else ["ssh", *SSH, box["ssh"], *cmd]

    def event(self, timeout):
        stage, data = self.queue.get(timeout=timeout)
        self.events.write(json.dumps([time.time(), stage, data]) + "\n")
        if data and data.get("state") == "checked" and data.get("refusal"):
            self.refusals.setdefault(data["arm"], {})[stage] = data["refusal"]
        if data and data.get("state") in {"restored", "untouched", "not restored"}:
            self.restored[stage] = data["state"]
        return stage, data

    def wait(self, wanted, timeout):
        end = min(time.time() + timeout, self.until - self.facts["restore_s"])
        pending = dict(wanted)
        while pending:
            stage, data = self.event(max(0, end - time.time()))
            if data is None or data.get("state") == "ended":
                raise RuntimeError(f"stage {stage} ended early: {data}")
            if data.get("state") == "finished" and data.get("rc") != 0:
                raise RuntimeError(f"stage {stage} exit {data.get('rc')}")
            if stage in pending and data.get("state") == pending[stage]:
                del pending[stage]

    def both(self, word, state, timeout):
        for line in self.lines.values():
            line.order(word)
        self.wait({0: state, 1: state}, timeout)

    def run(self):
        try:
            for stage in (1, 0):
                self.lines[stage] = Line(self, stage, self.queue, "1", str(self.until))
                self.wait({stage: "locked"}, 20)
            self.both("free", "free", self.facts["idle_s"] + 120)
            self.both("stop", "stopped", 330)
            # Check both ranks of the highest-priority experimental arm before loading any model.
            self.both("preflight D8-1", "checked", self.facts["memory_s"] + 30)
            if self.refusals.get("D8-1"):
                raise RuntimeError(f"D W8 native-plan precheck refused: {self.refusals['D8-1']}")
            for i, tag in enumerate(ARMS):
                remaining = self.until - self.facts["restore_s"] - time.time()
                budget = self.facts.get("seconds_per_arm", 660)
                future = list(ARMS)[i:]
                priority = sum(not name.startswith("D16") for name in future)
                if (tag.startswith("D16") and remaining < budget * (priority + 1)
                        or tag == "plain" and remaining < budget):
                    self.events.write(json.dumps([time.time(), -1, {"omitted": tag, "remaining": remaining}]) + "\n")
                    continue
                self.both("preflight " + tag, "checked", self.facts["memory_s"] + 30)
                if tag in self.refusals:
                    self.events.write(json.dumps([time.time(), -1, {"refused_before_load": tag,
                                                  "ranks": self.refusals[tag]}]) + "\n")
                    continue
                self.lines[1].order("arm " + tag)
                self.wait({1: "listening"}, 420)
                self.lines[0].order("arm " + tag)
                self.wait({0: "finished"}, 750)
                self.both("unload", "unloaded", 60)
        finally:
            for line in self.lines.values():
                line.close()
            ended = set()
            while self.lines.keys() - self.restored.keys() - ended and time.time() < self.until:
                try:
                    stage, data = self.event(max(0, self.until - time.time()))
                except queue.Empty:
                    break
                if data is None:
                    ended.add(stage)
            if set(self.restored) != set(self.lines) or "not restored" in self.restored.values():
                raise RuntimeError(f"restoration incomplete: {self.restored}")
            for line in self.lines.values():
                line.call.wait(timeout=20)
            self.events.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("restore_by", type=float, help="absolute UTC epoch seconds")
    parser.add_argument("--local", action="store_true", help="use CPU fixture directories")
    args = parser.parse_args()
    args.results.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    Run(args.results, args.restore_by, args.local).run()


if __name__ == "__main__":
    main()
