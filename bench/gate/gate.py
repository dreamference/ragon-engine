#!/usr/bin/env python3
"""The serving benchmark and memory-pressure gate (docs/serving-gate.md): loads L1-L4 and pressure steps P1-P4,
three repetitions, one record per load and step, a summary with every rule-7 field, and an exit code from the pass
rule (passrule.py).

    gate.sh --platform gb10 --build DIR [--previous RUNDIR] --out RUNDIR [--deadline HH:MM]
    python bench/gate/gate.py --platform win2 --build DIR ... (Windows: the same driver, bench/gate/win2.json)

--build is the CMake build directory holding ragon-serve. --previous is the run of the previous release; without it
the run is a baseline (outputs and throughput "not compared", every other check enforced). The platform profile
bench/gate/<platform>.json names the model files and production's flags; the files come from the Hugging Face cache
($HF_HUB_CACHE, else $HF_HOME/hub, else ~/.cache/huggingface/hub) and the agentlong bodies from --bodies.

Each repetition runs, each load on a server started for it as production starts it:
  L3+L4   cold start to the first token of the first agentlong turn; then a 100K-token conversation, an hour idle,
          and the next turn's time to first token (one idle hour per repetition, the other loads in between)
  L1      the 16 agentlong turns on one stream
  L2      4, 8 and 16 streams, cold and --warm
  P1      the two starts admission refuses: a host reserve no machine has, and a pool larger than the host
  P2, P4  L2 at 8 streams with the admission reserve of the profile; the ballast takes MemAvailable under it; then
          the ballast is released and L1 runs on the same server
  P3      L2 at 16 streams, --warm, on a pool sized for 8 sessions
The host's available memory and its pressure figure (bench/agentlong/hostmem.py: /proc/pressure/memory on Linux,
the hard page faults on Windows) are sampled every 0.5 s (samples.jsonl) and mem_guard.py runs beside every server.
Freeze watch: the longest gap between samples and between answers to /health; every step's processes are killed
by a watchdog after twice the step's estimate. A finished step is not run again: re-running the same command resumes. --deadline stops before a step that
cannot finish by then (exit 4, the summary says incomplete).

Exit: 0 the pass rule holds, 1 it fails, 2 the run could not start, 4 incomplete.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
from contextlib import ExitStack
import http.client
import json
import os
import random
import re
import shlex
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
WINDOWS = sys.platform == "win32"
# The pressure figure sampled every 0.5 s: the kernel's `full avg10` (%) on Linux; Windows has none, so the hard page
# faults, pages read from disk per second (bench/agentlong/hostmem.py).
PRESSURE_FIGURE = "pages input/s" if WINDOWS else "full avg10 %"
AGENTLONG = HERE.parent / "agentlong"
sys.path.insert(0, str(AGENTLONG))
sys.path.insert(0, str(HERE))
import passrule  # noqa: E402
from hostmem import AMD_COUNTERS, amdgpu_memory, mem_now  # noqa: E402
import run as al  # noqa: E402

PROBE = {"input": [{"role": "user", "content": [{"type": "input_text", "text": "Say ok."}]}], "stream": True,
         "store": False, "max_output_tokens": 4, "reasoning": {"effort": "none"}, "temperature": 0.0}

FREEZE_S = 30   # no answer from the box (the sampler) or the server (/health) for longer is a freeze
# The time each step takes on the GB10 validate box, with margin, for --deadline (seconds).
ESTIMATE = {"L3+L4": 4200, "L1": 600, "L2": 600, "P1": 120, "P2+P4": 1200, "P3": 720}


def utc():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def hub_cache():
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"])
    if os.environ.get("HF_HOME"):
        return Path(os.environ["HF_HOME"]) / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def snapshot(files):
    return hub_cache() / ("models--" + files["repo"].replace("/", "--")) / "snapshots" / files["revision"]


def override(args, extra):
    """Production's flags with some values replaced; a flag not in them is appended."""
    out, extra = list(args), dict(extra)
    for i, a in enumerate(out):
        if a in extra and i + 1 < len(out):
            out[i + 1] = str(extra.pop(a))
    for k, v in extra.items():
        out += [k, str(v)]
    return out



def loopback_port(port=0):
    """A loopback port the gate's servers can bind: port 0 picks a free one, a given port must be free (else None).
    A fixed default collided with a node's own services on the GB10 box (127.0.0.1:18100 is the accounts service)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", port))
        except OSError:
            return None
        return s.getsockname()[1]


class Sampler(threading.Thread):
    """MemAvailable and memory pressure every 0.5 s, labelled with the step running."""

    def __init__(self, path):
        super().__init__(daemon=True)
        self.f, self.label, self.stop = open(path, "a"), "idle", threading.Event()
        self.rows = {}

    def run(self):
        last = time.monotonic()
        while not self.stop.wait(0.5):
            s = mem_now()
            now = time.monotonic()
            s["gap_s"], last = now - last, now
            s["t"], s["step"] = round(time.time(), 2), self.label
            self.f.write(json.dumps(s) + "\n")
            self.f.flush()
            self.rows.setdefault(s["step"], []).append(s)

    def memory(self, label):
        rows = self.rows.get(label) or []
        p = [r["pressure"] for r in rows if r.get("pressure") is not None]
        m = [r["mem_available_mb"] for r in rows]
        gaps = [r["gap_s"] for r in rows]
        return {"samples": len(rows), "pressure_figure": PRESSURE_FIGURE,
                "pressure_peak": max(p) if p else None, "pressure_mean": round(sum(p) / len(p), 2) if p else None,
                "mem_available_mb_min": min(m) if m else None,
                "sample_gap_max_s": round(max(gaps), 1) if gaps else None,
                "memory_pressure": "0" if p and max(p) == 0 else ("peak %.2f mean %.2f" % (max(p), sum(p) / len(p))
                                                                   if p else None)}


def gpu_released(baseline, sample):
    """Both pools on every baseline adapter must return to within 1 GiB of their idle use."""
    if not baseline or sample.keys() != baseline.keys():
        return False
    for card, before in baseline.items():
        after = sample[card]
        if any(row.get(k) is None for row in (before, after) for k in AMD_COUNTERS):
            return False
        for pool in ("vram", "gtt"):
            used, total = pool + "_used", pool + "_total"
            if before[total] <= 0 or before[total] != after[total] or after[used] > before[used] + (1 << 30):
                return False
    return True


class GpuReleaseError(RuntimeError):
    """Another server must not start with the previous one's allocations still resident."""


def stop_child(proc):
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


class Server:
    """ragon-serve as production starts it, with mem_guard.sh beside it."""

    def __init__(self, gate, d, extra=None):
        self.g, self.d = gate, d
        self.args = override(gate.serve_args, extra or {})
        self.url = f"http://127.0.0.1:{gate.port}"
        self.log = d / "server.log"
        self.guard_log = d / "guard.log"
        self.p = self.guard = self.health = None

    def start(self):
        cmd = [str(self.g.binary)] + self.args
        (self.d / "server.cmd").write_text(shlex.join(cmd) + "\n")
        self.g.begin_gpu_check(self.d / "release.json")
        self.t_spawn = time.time()
        self.p = subprocess.Popen(cmd, stdout=open(self.log, "w"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                  env=self.g.server_env)
        self.g.watch(self.p)
        self.guard = subprocess.Popen([sys.executable, str(AGENTLONG / "mem_guard.py"), f"pid:{self.p.pid}",
                                       str(self.guard_log)], stdin=subprocess.DEVNULL)
        return self

    def wait_ready(self, timeout=900):
        t_end = time.time() + timeout
        while time.time() < t_end:
            if self.p.poll() is not None:
                raise RuntimeError(f"ragon-serve exited {self.p.returncode} while starting; see {self.log}")
            if http_status(self.url + "/health", timeout=2) == 200:
                self.health = Health(self.url, self.p)
                return time.time()
            time.sleep(0.2)
        raise RuntimeError(f"ragon-serve not ready after {timeout} s")

    def sparse_head(self):
        return "drafter head: sparse" in self.log.read_text(errors="replace")

    def guard_fired(self):
        t = self.guard_log.read_text(errors="replace") if self.guard_log.exists() else ""
        lines = [ln for ln in t.splitlines() if "killing" in ln]
        return (bool(lines), lines[0] if lines else "")

    def stop(self):
        if self.health:
            self.health.stop.set()
        if self.p and self.p.poll() is None:
            self.p.send_signal(signal.SIGTERM)
            try:
                self.p.wait(60)
            except subprocess.TimeoutExpired:
                self.p.kill()
                self.p.wait()
        if self.guard:
            try:
                self.guard.wait(5)
            except subprocess.TimeoutExpired:
                self.guard.kill()
        time.sleep(2)
        self.g.end_gpu_check(self.d / "release.json")

    def record(self):
        fired, line = self.guard_fired()
        return {"args": self.args, "sparse_head": self.sparse_head(), "log": str(self.log.relative_to(self.g.out)),
                "guard_fired": fired, "guard_line": line,
                "health_gap_max_s": self.health.gap_max() if self.health else None,
                "exit": self.p.poll() if self.p else None}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.stop()


class Health(threading.Thread):
    """The freeze watch: /health every second from the server's readiness on; the longest time without an answer.
    Over FREEZE_S (30 s) the box or the server froze (passrule)."""

    def __init__(self, url, p):
        super().__init__(daemon=True)
        self.url, self.p, self.stop, self.last, self.gap = url, p, threading.Event(), time.time(), 0.0
        self.start()

    def run(self):
        while not self.stop.wait(1.0) and self.p.poll() is None:
            status = http_status(self.url + "/health", timeout=FREEZE_S + 5)
            now = time.time()
            self.gap = max(self.gap, now - self.last)
            if status == 200:
                self.last = now

    def gap_max(self):
        return round(max(self.gap, time.time() - self.last), 1)


def http_status(url, timeout=5):
    u = __import__("urllib.parse").parse.urlparse(url)
    try:
        c = http.client.HTTPConnection(u.hostname, u.port, timeout=timeout)
        c.request("GET", u.path)
        r = c.getresponse()
        r.read()
        return r.status
    except OSError:
        return None


def post_probe(url, model):
    """One small request; the status, the error code and Retry-After of a refusal."""
    u = __import__("urllib.parse").parse.urlparse(url)
    body = dict(PROBE, model=model)
    try:
        c = http.client.HTTPConnection(u.hostname, u.port, timeout=120)
        c.request("POST", "/v1/responses", body=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        r = c.getresponse()
        data = r.read()
    except OSError as e:
        return {"status": None, "error": str(e)}
    code = None
    if r.status != 200:
        try:
            j = json.loads(data)
            code = (j.get("error") or {}).get("code") if isinstance(j.get("error"), dict) else j.get("code")
        except ValueError:
            pass
        if code is None and b"host_memory_low" in data:
            code = "host_memory_low"
    return {"status": r.status, "code": code, "retry_after": r.getheader("Retry-After"), "t": round(time.time(), 2)}


def eviction_count(url, metric="session_evictions_total"):
    try:
        c = http.client.HTTPConnection("127.0.0.1", int(url.rsplit(":", 1)[1]), timeout=10)
        c.request("GET", "/metrics")
        txt = c.getresponse().read().decode()
    except OSError:
        return None
    v = re.findall(r"^ragon:" + re.escape(metric) + r"(?:\{[^}]*\})? ([0-9.e+-]+)$", txt, re.M)
    return sum(float(x) for x in v) if v else None


def l3_first_turn(bodies_path):
    """L3's request: the first agentlong turn, greedy as run.py sends it. The stored bodies carry no temperature, so
    as stored they are sampled at the checkpoint's default (1.0) from a seed drawn at each server start: 3 of 3 cold
    starts gave 3 different outputs on GB10."""
    with open(bodies_path) as f:
        first = json.loads(f.readline())
    return first["id"], dict(first["body"], temperature=0.0)


def long_conversation(seed=20261201, chars=300_000):
    """The L4 conversation: a deterministic record list of about 100K tokens (3.0 characters per token on this
    tokenizer) and a question about it; the hash of its text goes in the summary."""
    rng = random.Random(seed)
    syl = ["ka", "lo", "mi", "ru", "te", "va", "shi", "no", "pe", "da", "zu", "re", "fo", "gi", "ba", "ne"]
    words = ["".join(rng.choice(syl) for _ in range(rng.randint(2, 4))) for _ in range(800)]
    lines, n = [], 0
    while sum(len(x) + 1 for x in lines) < chars:
        n += 1
        lines.append(f"record {n:05d}: " + " ".join(rng.choice(words) for _ in range(10)) +
                     f" value={rng.randint(0, 999)}")
    text = "Here is a log of records.\n" + "\n".join(lines)
    q1 = text + "\n\nWhich record has the largest value? Answer with the record number only."
    q2 = "What is the value of record 00001? Answer with the number only."
    return q1, q2, hashlib.sha256((q1 + "\n" + q2).encode()).hexdigest()


def assistant_text(r):
    return "".join(v for k, v in (r.get("text") or {}).items() if k == "response.output_text.delta")


class Gate:
    def __init__(self, a):
        self.a = a
        self.out = Path(a.out).resolve()
        self.out.mkdir(parents=True, exist_ok=True)
        self.profile = json.load(open(a.profile or HERE / f"{a.platform}.json"))
        pr = self.profile
        self.binary = Path(a.build).resolve() / ("ragon-serve.exe" if WINDOWS else "ragon-serve")
        self.port = loopback_port(a.port)
        if self.port is None:
            print(f"gate: 127.0.0.1:{a.port} is in use; pass a free --port or leave it out", file=sys.stderr)
            raise SystemExit(2)   # a setup error, as the other ones
        self.model_name = pr["served_model_name"]
        # A profile's file entry may name its directory ("dir", a box without a Hugging Face cache); else the cache.
        self.snaps = {k: Path(pr[k]["dir"]) if pr[k].get("dir") else snapshot(pr[k])
                      for k in ("model", "draft", "sparse_head")}
        self.estimate = dict(ESTIMATE, **pr.get("estimate", {}))
        self.serve_args = ["--model", str(self.snaps["model"]), "--served-model-name", self.model_name,
                           "--host", "127.0.0.1", "--port", str(self.port), "--draft", str(self.snaps["draft"]),
                           "--sparse-head-dir", str(self.snaps["sparse_head"])] + pr["serve_args"]
        self.deadline = None
        if a.deadline:
            hh, mm = map(int, a.deadline.split(":"))
            now = datetime.datetime.now(datetime.timezone.utc)
            d = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
            self.deadline = (d if d > now else d + datetime.timedelta(days=1)).timestamp()
        self.sampler = Sampler(self.out / "samples.jsonl")
        # The server's environment: the profile's variables, and its PATH entries first (a Windows box's runtime DLLs).
        self.server_env = dict(os.environ, **pr.get("env", {}))
        if pr.get("path"):
            self.server_env["PATH"] = os.pathsep.join(pr["path"] + [self.server_env.get("PATH", "")])
        self.procs, self.watchdog_line = [], None
        self.check_gpu = pr.get("platform") == "strix_linux"

    def begin_gpu_check(self, path):
        if not self.check_gpu:
            return
        before = amdgpu_memory()
        baseline_file = self.out / "amdgpu-baseline.json"
        baseline = json.loads(baseline_file.read_text()) if baseline_file.exists() else before
        if not gpu_released(baseline, before):
            raise GpuReleaseError(f"incomplete AMD counters or device above its idle baseline: {before}")
        if not baseline_file.exists():
            baseline_file.write_text(json.dumps(baseline) + "\n")
        path.write_text(json.dumps({"baseline": baseline, "before": before, "ok": False}) + "\n")

    def end_gpu_check(self, path):
        if not self.check_gpu:
            return
        check = json.loads(path.read_text())
        deadline = time.monotonic() + 10
        while True:
            check["after"] = amdgpu_memory()
            check["ok"] = gpu_released(check["baseline"], check["after"])
            if check["ok"] or time.monotonic() >= deadline:
                break
            time.sleep(0.5)
        path.write_text(json.dumps(check) + "\n")
        if not check["ok"]:
            raise GpuReleaseError(f"AMD memory did not return to baseline; see {path}")

    def releases(self, rep, step):
        group = {"L3": "L3+L4", "L4": "L3+L4", "P2": "P2+P4", "P4": "P2+P4"}.get(step, step)
        names = self.profile["p1_cases"] if step == "P1" else ["release"]
        result = {}
        for name in names:
            path = self.out / f"rep{rep}" / group / (name + ".json")
            result[name] = json.loads(path.read_text()) if path.exists() else {"ok": False}
        return result

    # --- the step watchdog ---
    def watch(self, p):
        """A process the step watchdog kills when the step overruns (servers, the ballast)."""
        self.procs.append(p)
        return p

    def arm(self, name, est):
        """Before each step: after twice its estimate (at least 10 min) every process of the step is killed by its
        process id and the step records why. A hung step is a FAIL, never a retry."""
        self.procs, self.watchdog_line = [], None
        done, limit = threading.Event(), max(2 * est, 600)

        def fire():
            if done.wait(limit):
                return
            self.watchdog_line = f"{utc()} watchdog: {name} over {limit:.0f} s; killed " + ", ".join(
                str(p.pid) for p in self.procs if p.poll() is None)
            print(self.watchdog_line, flush=True)
            for p in self.procs:
                if p.poll() is None:
                    p.kill()
        threading.Thread(target=fire, daemon=True).start()
        return done

    # --- plumbing ---
    def path(self, rep, step):
        return self.out / f"rep{rep}" / f"{step}.json"

    def done(self, rep, step):
        p = self.path(rep, step)
        return (p.exists() and json.loads(p.read_text()).get("done") and
                (not self.check_gpu or all(c["ok"] for c in self.releases(rep, step).values())))

    def save(self, rep, step, rec):
        rec.update(step=step, rep=rep)
        rec.setdefault("watchdog", self.watchdog_line)
        rec.setdefault("memory", self.sampler.memory(f"{step}#{rep}"))
        p = self.path(rep, step)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec, indent=1) + "\n")
        tmp.replace(p)

    def time_left(self, est):
        return self.deadline is None or time.time() + est <= self.deadline

    def n_streams(self, url, n, out, label, warm=False):
        cmd = [sys.executable, str(AGENTLONG / "n_streams.py"), "--url", url, "--streams", str(n), "--out", str(out),
               "--label", label, "--bodies", self.a.bodies] + (["--warm"] if warm else [])
        with open(str(out) + ".log", "w") as log:
            rc = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        return rc

    def load_requests(self, out):
        reqs, summ = al_load(out)
        outputs = {f"{r['id']}#{r['rep']}": r["text_sha256"] for r in reqs if not r.get("error")}
        errors = [f"{r['id']}#{r['rep']}: {r['error']}" for r in reqs if r.get("error")]
        keys = ("stream_decode_tps_mean", "aggregate_e2e_tps", "ttft_median_s", "ttft_max_s", "wall_s",
                "output_tokens", "requests", "errors")
        return outputs, errors, {k: summ.get(k) for k in keys}

    # --- steps ---
    def step_l3_l4(self, rep):
        d = self.out / f"rep{rep}" / "L3+L4"
        d.mkdir(parents=True, exist_ok=True)
        first_id, first_body = l3_first_turn(self.a.bodies)
        q1, q2, conv_sha = long_conversation()
        self.sampler.label = f"L3#{rep}"
        cache_before = mem_now().get("cached_mb")
        with Server(self, d).start() as s:
            t_ready = s.wait_ready()
            t_send = time.time()
            r = al.send(s.url, first_body)
            if r.get("error"):
                raise RuntimeError("L3 first turn: " + r["error"])
            l3 = {"done": True, "server": s.record(), "page_cache_mb_at_start": cache_before,
                  "cold_start_s": round(t_send - s.t_spawn + r["ttft"], 2), "ready_s": round(t_ready - s.t_spawn, 2),
                  "outputs": {f"{first_id}#0": r["text_sha256"]}, "first_turn_ttft_s": round(r["ttft"], 3)}
            l3["metrics"] = {"cold_start_s": l3["cold_start_s"]}
            self.save(rep, "L3", l3)

            self.sampler.label = f"L4#{rep}"
            key = f"gate-l4-rep{rep}"
            t1 = {"model": self.model_name, "input": [{"type": "message", "role": "user",
                                                        "content": [{"type": "input_text", "text": q1}]}],
                  "stream": True, "store": False, "max_output_tokens": 32, "reasoning": {"effort": "none"},
                  "temperature": 0.0, "prompt_cache_key": key}
            a1 = al.send(s.url, t1)
            if a1.get("error"):
                raise RuntimeError("L4 first turn: " + a1["error"])
            self.sampler.label = f"L4-idle#{rep}"
            t_idle = time.time()
            time.sleep(self.a.l4_idle_s)
            idle_s = time.time() - t_idle
            self.sampler.label = f"L4#{rep}"
            t2 = dict(t1, input=t1["input"] + [
                {"type": "message", "role": "assistant", "content": [{"type": "output_text",
                                                                     "text": assistant_text(a1)}]},
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": q2}]}])
            a2 = al.send(s.url, t2)
            if a2.get("error"):
                raise RuntimeError("L4 return turn: " + a2["error"])
            u1, u2 = a1.get("usage") or {}, a2.get("usage") or {}
            cached = (u2.get("input_tokens_details") or {}).get("cached_tokens")
            l4 = {"done": True, "server": s.record(), "conversation_sha256": conv_sha, "idle_s": round(idle_s, 1),
                  "first_turn": {"ttft_s": round(a1["ttft"], 3), "prompt_tokens": u1.get("input_tokens"),
                                 "output_tokens": u1.get("output_tokens")},
                  "ttft_s": round(a2["ttft"], 3), "prompt_tokens": u2.get("input_tokens"), "cached_tokens": cached,
                  "outputs": {"turn1": a1["text_sha256"], "turn2": a2["text_sha256"]},
                  "idle_memory": self.sampler.memory(f"L4-idle#{rep}")}
            l4["metrics"] = {"ttft_s": l4["ttft_s"]}
            self.save(rep, "L4", l4)

    def step_load(self, rep, step, n, warm):
        d = self.out / f"rep{rep}" / step
        d.mkdir(parents=True, exist_ok=True)
        self.sampler.label = f"{step}#{rep}"
        with Server(self, d).start() as s:
            s.wait_ready()
            rc = self.n_streams(s.url, n, d / "requests.jsonl", f"{step}-rep{rep}", warm)
            outputs, errors, metrics = self.load_requests(d / "requests.jsonl")
            self.save(rep, step, {"done": rc == 0, "exit": rc, "server": s.record(), "outputs": outputs,
                                  "errors": len(errors), "error_lines": errors[:10], "metrics": metrics})

    def step_p1(self, rep):
        d = self.out / f"rep{rep}" / "P1"
        d.mkdir(parents=True, exist_ok=True)
        self.sampler.label = f"P1#{rep}"
        res = []
        for case, extra in self.profile["p1_cases"].items():
            cmd = [str(self.binary)] + override(self.serve_args, extra)
            check_path = d / (case + ".json")
            self.begin_gpu_check(check_path)
            t0 = time.time()
            with open(d / f"{case}.log", "w") as log:
                with subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                      env=self.server_env) as proc:
                    guard = subprocess.Popen([sys.executable, str(AGENTLONG / "mem_guard.py"), f"pid:{proc.pid}",
                                              str(d / f"{case}-guard.log")])
                    try:
                        rc = proc.wait(300)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                        rc = None
                    finally:
                        guard.terminate()
                        guard.wait()
            txt = (d / f"{case}.log").read_text(errors="replace")
            self.end_gpu_check(check_path)
            reason = next((ln.strip() for ln in txt.splitlines() if "refus" in ln), "")
            res.append({"case": case, "flags": extra, "exit": rc, "seconds": round(time.time() - t0, 1),
                        "reason": reason[:300], "loading_seen": bool(re.search(r"^loading", txt, re.M))})
        self.save(rep, "P1", {"done": True, "refusals": res})

    def step_p2_p4(self, rep):
        d = self.out / f"rep{rep}" / "P2+P4"
        d.mkdir(parents=True, exist_ok=True)
        cfg = self.profile["p2"]
        self.sampler.label = f"P2#{rep}"
        with Server(self, d, cfg["server_flags"]).start() as s, ExitStack() as children:
            s.wait_ready()
            reserve = int(cfg["server_flags"]["--admit-reserve-mb"])
            req = d / "requests.jsonl"
            load = subprocess.Popen([sys.executable, str(AGENTLONG / "n_streams.py"), "--url", s.url, "--streams",
                                     str(cfg["streams"]), "--out", str(req), "--label", f"P2-rep{rep}", "--bodies",
                                     self.a.bodies], stdout=open(str(req) + ".log", "w"), stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL)
            children.callback(stop_child, self.watch(load))
            time.sleep(cfg["ballast_after_s"])
            blog = d / "ballast.jsonl"
            ballast = self.watch(subprocess.Popen([sys.executable, str(HERE / "ballast.py"), "--target-mb",
                                                   str(cfg["target_mb"]), "--max-seconds", "3600", "--log",
                                                   str(blog)], stdin=subprocess.DEVNULL))
            children.callback(stop_child, ballast)
            # /health every second; a probe request every second once MemAvailable is under the reserve; until the
            # load has finished and at least one probe was sent (or 300 s passed without the reserve crossed).
            probes, health, t_b, crossed = [], [], time.time(), None
            while True:
                health.append(http_status(s.url + "/health", timeout=5))
                if mem_now()["mem_available_mb"] < reserve:
                    crossed = crossed or time.time()
                    probes.append(post_probe(s.url, self.model_name))
                if load.poll() is not None and (crossed or time.time() - t_b > 300):
                    break
                time.sleep(1.0)
            refused = [p for p in probes if p.get("status") == 503]
            outputs, errors, metrics = self.load_requests(req)
            fired, line = s.guard_fired()
            n_refused = sum(1 for e in errors if "503" in e and "host_memory_low" in e)
            other = [e for e in errors if not ("503" in e and "host_memory_low" in e)]
            requests, _ = al_load(req)
            finished = [r for r in requests if not r.get("error")]
            overlap = sum(1 for r in finished if crossed and r.get("out", 0) > 0
                          and r["t_first"] <= crossed <= r["t_end"])
            with open(self.a.bodies) as bodies:
                expected = sorted(f"{json.loads(line)['id']}#0" for line in bodies)
            accounted = (sorted(f"{r['id']}#{r['rep']}" for r in requests) == expected
                         and bool(finished) and all(r.get("status") in ("completed", "incomplete") for r in finished))
            p2_mem = self.sampler.memory(f"P2#{rep}")
            self.save(rep, "P2", {"done": load.returncode == 0, "exit": load.returncode, "server": s.record(),
                                  "admit_reserve_mb": reserve, "ballast_target_mb": cfg["target_mb"],
                                  "probe": refused[0] if refused else (probes[0] if probes else {}),
                                  "probes": len(probes), "probes_refused": len(refused),
                                  "reserve_crossed_after_s": round(crossed - t_b, 1) if crossed else None,
                                  "health_checks": len(health), "health_failures": sum(1 for h in health if h != 200),
                                  "guard_fired": fired, "guard_line": line,
                                  "mem_available_mb_min": p2_mem["mem_available_mb_min"], "memory": p2_mem,
                                  "outputs": outputs, "turns_accounted": accounted, "streams_across_pressure": overlap, "refused": n_refused, "other_errors": other[:10],
                                  "metrics": metrics})

            self.sampler.label = f"P4#{rep}"
            t_rel = time.time()
            ballast.terminate()   # SIGTERM on Linux (it frees and logs), TerminateProcess on Windows (the OS frees)
            ballast.wait(60)
            admitted = None
            while time.time() - t_rel < 120:
                if post_probe(s.url, self.model_name).get("status") == 200:
                    admitted = round(time.time() - t_rel, 2)
                    break
                time.sleep(0.5)
            l1 = d / "l1.jsonl"
            rc = self.n_streams(s.url, 1, l1, f"P4-rep{rep}")
            outputs, errors, metrics = self.load_requests(l1)
            # Its time to first token is a cache hit (P2 sent the same turns): only decode is compared with L1.
            self.save(rep, "P4", {"done": rc == 0 and admitted is not None, "exit": rc, "server": s.record(),
                                  "admitted_after_s": admitted, "outputs_info": outputs, "errors": len(errors),
                                  "metrics": metrics})

    def step_p3(self, rep):
        d = self.out / f"rep{rep}" / "P3"
        d.mkdir(parents=True, exist_ok=True)
        cfg = self.profile["p3"]
        self.sampler.label = f"P3#{rep}"
        with Server(self, d, cfg["server_flags"]).start() as s:
            s.wait_ready()
            paged = "--kv-pool-mb" in cfg["server_flags"]
            e0 = eviction_count(s.url)
            kv0 = eviction_count(s.url, "kv_session_evictions_total") if paged else None
            rc = self.n_streams(s.url, cfg["streams"], d / "requests.jsonl", f"P3-rep{rep}", warm=cfg["warm"])
            e1 = eviction_count(s.url)
            outputs, errors, metrics = self.load_requests(d / "requests.jsonl")
            pressure = {}
            if paged:
                kv1 = eviction_count(s.url, "kv_session_evictions_total")
                pressure["kv_session_evictions"] = None if kv0 is None or kv1 is None else kv1 - kv0
                log = s.log.read_text(errors="replace")
                pressure["kv_reclaims"] = len(re.findall(r"^KV pool: (?:idle session .* evicted|[0-9]+ prefix KV store entries evicted)", log, re.M))
            self.save(rep, "P3", {**pressure, "done": rc == 0, "exit": rc, "server": s.record(),
                                  "outputs": outputs, "errors": len(errors), "error_lines": errors[:10],
                                  "evictions": None if e0 is None or e1 is None else e1 - e0, "metrics": metrics})

    # --- the run ---
    def plan(self, rep):
        steps = [("L3+L4", ["L3", "L4"], lambda: self.step_l3_l4(rep), self.estimate["L3+L4"] - 3600 + self.a.l4_idle_s),
                 ("L1", ["L1"], lambda: self.step_load(rep, "L1", 1, False), self.estimate["L1"])]
        for n in passrule.STREAMS:
            for m in ("cold", "warm"):
                st = f"L2-{n}-{m}"
                steps.append((st, [st], lambda st=st, n=n, m=m: self.step_load(rep, st, n, m == "warm"),
                              self.estimate["L2"]))
        steps += [("P1", ["P1"], lambda: self.step_p1(rep), self.estimate["P1"]),
                  ("P2+P4", ["P2", "P4"], lambda: self.step_p2_p4(rep), self.estimate["P2+P4"]),
                  ("P3", ["P3"], lambda: self.step_p3(rep), self.estimate["P3"])]
        only = set(self.a.steps.split(",")) if self.a.steps else None
        return [s for s in steps if only is None or s[0] in only]

    def records(self):
        recs = {}
        for rep in range(1, self.a.reps + 1):
            for step in passrule.STEPS:
                p = self.path(rep, step)
                if p.exists():
                    record = json.loads(p.read_text())
                    if step == "P3" and "kv_reclaims" in record and "kv_session_evictions" not in record:
                        # Older pooled runs saved only the slot-replacement metric. Each idle-session
                        # line accompanies one increment of kv_session_evictions_total in the server.
                        log = p.parent / "P3/server.log"
                        record["kv_session_evictions"] = None
                        if log.is_file():
                            events = re.findall(r"^KV pool: idle session [0-9]+ evicted \(", log.read_text(errors="replace"), re.M)
                            record["kv_session_evictions"] = len(events)
                    if self.check_gpu:
                        record["gpu_release"] = self.releases(rep, step)
                    recs.setdefault(step, []).append(record)
        return recs

    def run(self):
        for k, p in self.snaps.items():
            if not p.is_dir():
                print(f"gate: {k} snapshot {p} not found", file=sys.stderr)
                return 2
        if not self.binary.exists():
            print(f"gate: {self.binary} not found", file=sys.stderr)
            return 2
        self.sampler.start()
        complete = True
        for rep in range(1, self.a.reps + 1):
            for name, recs, fn, est in self.plan(rep):
                if all(self.done(rep, r) for r in recs):
                    continue
                if not self.time_left(est):
                    print(f"gate: {name} of repetition {rep} cannot finish before the deadline; stopping",
                          file=sys.stderr)
                    complete = False
                    break
                print(f"{utc()} rep {rep} {name}", flush=True)
                armed = self.arm(f"{name} of repetition {rep}", est)
                try:
                    fn()
                except GpuReleaseError:
                    self.sampler.stop.set()
                    self.summarize(False)
                    raise
                except Exception as e:  # noqa: BLE001 - the step's failure is recorded, the run goes on
                    for r in recs:
                        if not self.path(rep, r).exists():
                            self.save(rep, r, {"done": False, "failure": f"{type(e).__name__}: {e}"})
                    print(f"{utc()} rep {rep} {name} failed: {e}", flush=True)
                finally:
                    armed.set()
            if not complete:
                break
        if complete:
            complete = self.rerun_l1()
        self.sampler.stop.set()
        return self.summarize(complete)

    def rerun_l1(self):
        """An L1 spread above 5% of its median: L1 once more, three times; the second set is the number."""
        recs = [r for r in self.records().get("L1") or [] if r.get("done")]
        st = passrule.stats([(r.get("metrics") or {}).get("stream_decode_tps_mean") for r in recs])
        if not st["median"] or st["spread"] / st["median"] <= passrule.L1_SPREAD_RERUN:
            return True
        if (self.out / "L1-first.json").exists():
            return True
        if not self.time_left(self.a.reps * self.estimate["L1"]):
            return False
        (self.out / "L1-first.json").write_text(json.dumps(recs, indent=1) + "\n")
        for rep in range(1, self.a.reps + 1):
            print(f"{utc()} rep {rep} L1 (rerun: spread {st['spread']} of {st['median']})", flush=True)
            self.step_load(rep, "L1", 1, False)
        return True

    def summarize(self, complete):
        pr = self.profile
        recs = self.records()
        prev = None
        if self.a.previous:
            prev = json.load(open(Path(self.a.previous) / "summary.json"))
        checks = passrule.evaluate(recs, prev, self.a.reps)
        ok = passrule.verdict(checks)
        manifest = (AGENTLONG / "manifest.json").read_bytes()
        cmd = [str(HERE / "gate.sh"), "--platform", self.a.platform, "--build", self.a.build, "--out", self.a.out]
        if self.a.previous:
            cmd += ["--previous", self.a.previous]
        ref = {}
        for step in passrule.OUTPUT_STEPS:
            r = [x for x in recs.get(step) or [] if x.get("done")]
            if r:
                ref[step] = r[0].get("outputs") or {}
        mem = {f"{s}#{r.get('rep')}": r.get("memory") for s in passrule.STEPS for r in recs.get(s) or []}
        summary = {
            "gate": "docs/serving-gate.md", "platform": self.a.platform, "box": pr["box"],
            "build": {"commit": self.a.commit or build_commit(Path(self.a.build)), "dir": self.a.build},
            "model": pr["model"], "draft": pr["draft"], "sparse_head": pr["sparse_head"],
            "prompts": {"agentlong_manifest_sha256": hashlib.sha256(manifest).hexdigest(),
                        "l4_conversation_sha256": long_conversation()[2]},
            "repetitions": self.a.reps, "command": shlex.join(cmd), "previous": self.a.previous,
            "l4_idle_s": self.a.l4_idle_s, "l1_first_set": json.loads((self.out / "L1-first.json").read_text())
            if (self.out / "L1-first.json").exists() else None,
            "serve_args": pr["serve_args"], "server_env": pr.get("env", {}), "pressure_figure": PRESSURE_FIGURE,
            "p_steps": {"p1_cases": pr["p1_cases"], "p2": pr["p2"], "p3": pr["p3"]},
            "complete": complete, "pass": ok and complete,
            "outputs_agree_with_reference": passrule.agreement(checks),
            "loads": passrule.loads(recs), "memory_pressure": mem, "checks": checks,
            "reference_outputs": ref, "records": recs, "written": utc()}
        (self.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
        print(passrule.render(checks))
        print(("PASS" if ok else "FAIL") + ("" if complete else " (incomplete)"))
        if not complete:
            return 4
        return 0 if ok else 1


def al_load(path):
    if not Path(path).exists():
        return [], {}
    recs = [json.loads(ln) for ln in open(path) if ln.strip()]
    return [r for r in recs if r.get("kind") == "request"], next((r for r in recs if r.get("summary")), {})


def build_commit(build):
    try:
        src = next(ln.split("=", 1)[1].strip() for ln in open(build / "CMakeCache.txt")
                   if ln.startswith("CMAKE_HOME_DIRECTORY"))
        return subprocess.check_output(["git", "-C", src, "rev-parse", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, StopIteration, subprocess.CalledProcessError):
        return "unknown (pass --commit)"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--platform", required=True)
    ap.add_argument("--build", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--previous")
    ap.add_argument("--profile", help="default bench/gate/<platform>.json")
    ap.add_argument("--commit", help="the build's commit, when its source is not a git checkout")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--port", type=int, default=0, help="loopback port of the servers; default a free one")
    ap.add_argument("--deadline", help="HH:MM UTC: no step starts that cannot finish by then")
    ap.add_argument("--steps", help="only these steps (comma-separated: L3+L4,L1,L2-4-cold,...,P1,P2+P4,P3)")
    ap.add_argument("--l4-idle-s", type=float, default=3600)
    ap.add_argument("--bodies", default=os.path.expanduser("~/bench-sets/agentlong/bodies.jsonl"))
    ap.add_argument("--summarize", action="store_true", help="write the summary from the records so far")
    a = ap.parse_args(argv)
    g = Gate(a)
    if a.summarize:
        return g.summarize(True)
    return g.run()


if __name__ == "__main__":
    sys.exit(main())
