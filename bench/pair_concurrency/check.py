"""Check the evidence from the two-stage concurrency benchmark."""
import argparse
import json
import math
import re
from pathlib import Path

NAMES = ("code-11", "code-12", "code-09", "code-15")
ARMS = ("plain_base", "plain_one", "base_first", "one", "two", "four", "base_last")
WIDTH = {"two": 2, "four": 4}
# bf16, context 65536, draft 3 and a 1040/704 MiB store; admission-test table.
PLANS = {1: (99686215996, 104743329558), 2: (100444631726, 104743329558),
         4: (101961463196, 105752520796)}
PLAIN = (98340237516, 98705212110)
MIB = 1 << 20


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check(folder):
    events = rows(folder / "events.jsonl")
    identities = json.loads((folder / "identity.json").read_text())
    results = {}
    saved = {}
    failures = []
    for arm in ARMS:
        questions = rows(folder / f"{arm}.jsonl")
        require(sorted(q["prompt_id"] for q in questions) == sorted(NAMES), f"{arm}: question set")
        width = WIDTH.get(arm, 1)
        plain = arm.startswith("plain")
        ref = saved.get("plain_base" if plain else "base_first")
        durations = {}
        intervals = []
        tokens = 0
        for q in questions:
            identity = q["run"]
            role = "base" if arm in {"plain_base", "base_first", "base_last"} else "head"
            require(identity["build"] == identities[role] and identity["weights"] == "bf16"
                    and identity["cut"] == 24 and identity["layers"] == 45 and identity["max_chunk"] == 512
                    and identity["ckpt"] == identities["ckpt"]
                    and identity.get("draft", 0) == (0 if plain else 3)
                    and identity.get("reuse_mb", 0) == (0 if plain else 1040),
                    f"{arm}: program, checkpoint or settings mismatch")
            name = q["prompt_id"]
            ids = q["ids"]
            require(0 < len(ids) <= 128 and all(type(t) is int and t >= 0 for t in ids), f"{arm}/{name}: ids")
            require(q["end"] in {"stop", "max_new"} and (q["end"] != "max_new" or len(ids) == 128),
                    f"{arm}/{name}: incomplete")
            require(q["effort"] == "high" and q["max_new"] == 128, f"{arm}/{name}: settings")
            if ref:
                fields = ["ids", "end", "prompt_sha256", "effort", "max_new", "n_prompt"]
                if width == 1:
                    fields.extend(["digests", "gaps"])
                    if not plain:
                        fields.extend(["steps", "drafted", "accepted", "proposed", "reused"])
                for key in fields:
                    if q[key] != ref[name][key]:
                        failures.append(f"{arm}/{name}: {key} mismatch")
            ms = q["prefill_ms"] + q["decode_ms"]
            require(math.isfinite(ms) and ms > 0, f"{arm}/{name}: duration")
            durations[name] = len(ids) * 1000 / ms
            tokens += len(ids)
            if width > 1:
                begin = q["start_ms"]
                intervals.append((begin, begin + ms))
        visible = [e for _, stage, e in events if stage == 0 and e and e.get("arm") == arm and "event" in e]
        starts = [e["monotonic"] for e in visible if e["event"].startswith("stop set:")]
        finishes = [(e["event"].split()[0], e["monotonic"]) for e in visible if " prompt tokens, " in e["event"]]
        require(len(starts) == 1 and sorted(n for n, _ in finishes) == sorted(NAMES), f"{arm}: timing marks")
        elapsed = max(t for _, t in finishes) - starts[0]
        require(elapsed > 0, f"{arm}: nonpositive batch time")
        overlap = max((sum(a <= x < b for a, b in intervals) for x, _ in intervals), default=1)
        if overlap != width:
            failures.append(f"{arm}: peak overlap {overlap}, expected {width}")
        memory = []
        for stage in range(2):
            samples = rows(folder / f"{arm}.{stage}.mem")
            require(len(samples) >= 2, f"{arm}/{stage}: memory samples")
            peak = [device + rss / 1024 for _, _, device, rss, _ in samples if device is not None and rss is not None]
            require(peak, f"{arm}/{stage}: no process memory reading")
            minimum = min(s[1] for s in samples)
            gap = max(b[0] - a[0] for a, b in zip(samples, samples[1:]))
            if minimum <= 8192 or gap > 6 or any(s[4] for s in samples):
                failures.append(f"{arm}/{stage}: floor, sampler gap or foreign GPU")
            plan = (PLAIN if plain else PLANS[width])[stage] / MIB
            logs = (folder / f"{arm}.{stage}.log").read_text()
            announced = re.search(rf"stage {stage}: plans ([0-9.]+) GiB", logs)
            require(announced and abs(float(announced[1]) - plan / 1024) <= .0051,
                    f"{arm}/{stage}: planned bytes or settings differ from admission table")
            require(" loaded in " in logs, f"{arm}/{stage}: missing load marker")
            if max(peak) > plan:
                failures.append(f"{arm}/{stage}: footprint above plan")
            memory.append(dict(free=minimum, peak=max(peak), plan=plan, gap=gap))
        saved[arm] = {q["prompt_id"]: q for q in questions}
        results[arm] = dict(per_question=durations, total=tokens / elapsed, elapsed=elapsed,
                            overlap=overlap, memory=memory)
    for name in (*NAMES, "total"):
        def speed(arm):
            return results[arm]["total"] if name == "total" else results[arm]["per_question"][name]
        if speed("one") < min(speed("base_first"), speed("base_last")):
            failures.append(f"one/{name}: below observed base range")
    if results["two"]["total"] <= results["one"]["total"]:
        failures.append("two: aggregate did not rise")
    for arm in ("two", "four"):
        n = WIDTH[arm]
        for stage in range(2):
            # Stage 1 provisions a second place even when only one question runs.
            per = (PLANS[4][stage] - PLANS[2][stage]) / (2 * MIB)
            growth = results[arm]["memory"][stage]["peak"] - results["one"]["memory"][stage]["peak"]
            if growth > (n - 1) * per:
                failures.append(f"{arm}/{stage}: {growth:.1f} MiB growth exceeds {(n - 1) * per:.1f}")
    for stage in range(2):
        signals = [e for _, s, e in events if s == stage and e]
        require(any(e.get("rc") == 64 and "--conversations" in e.get("refusal", "") for e in signals),
                f"{stage}: missing excess-place refusal")
        require(any(e.get("state") == "restored" for e in signals), f"{stage}: missing restoration")
    return dict(results=results, failures=failures)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    verdict = check(args.folder)
    print(json.dumps(verdict, indent=2))
    raise SystemExit(bool(verdict["failures"]))
