#!/usr/bin/env python3
"""The serving benchmark and memory-pressure gate (docs/serving-gate.md): loads L1-L4 and pressure steps P1-P4,
three repetitions, one record per load and step, a summary with every rule-7 field, and an exit code from the pass
rule (passrule.py).

    gate.sh --platform gb10 --build DIR [--previous RUNDIR] --out RUNDIR [--deadline HH:MM]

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
Available memory and the memory pressure (hostmem.py: MemAvailable and PSI on Linux, the page counts and the kernel's
pressure level on macOS) are sampled every 0.5 s (samples.jsonl) and mem_guard.sh runs beside every server. A gap
of more than FREEZE_S between two samples is a freeze. On SIGTERM (mac-hold's expiry) the servers and the ballast
are stopped before the driver exits. A finished step is not run again: re-running the same command resumes. --deadline stops before a step that
cannot finish by then (exit 4, the summary says incomplete).

Before every server start the gate makes room (make_room: its ballast gone; on Linux the page cache pushed out), and
records the prefix KV store each server got; an L1 or P2+P4 whose server got less than it asked for runs once more, the first
attempt kept beside it, and a second short store leaves the run a SETUP FAULT.

Exit: 0 the pass rule holds, 1 it fails, 2 the run could not start, 4 incomplete or a setup fault.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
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
AGENTLONG = HERE.parent / "agentlong"
sys.path.insert(0, str(AGENTLONG))
sys.path.insert(0, str(HERE))
import hostmem  # noqa: E402
import passrule  # noqa: E402
import run as al  # noqa: E402

PROBE = {"input": [{"role": "user", "content": [{"type": "input_text", "text": "Say ok."}]}], "stream": True,
         "store": False, "max_output_tokens": 4, "reasoning": {"effort": "none"}, "temperature": 0.0}

# The time each step takes on the GB10 validate box, with margin, for --deadline (seconds); each server start adds
# ROOM_WAIT_S at most for make_room.
ESTIMATE = {"L3+L4": 4200, "L1": 600, "L2": 600, "P1": 120, "P2+P4": 1200, "P3": 720}
# macOS P2+P4 adds the ballast-only control: a server start, its settle, 60 s and the stop (MAC_CONTROL_S), plus the
# ballast held as long as P2 held it, which is about as long as the rep's L2 run at P2's stream count took.
MAC_CONTROL_S = 600
NO_SWAP_RULE_MB = 1 << 30   # mem_guard.sh's swap limit for a server whose swap is judged by the control instead

# make_room: before every server start the gate's ballast pushes the page cache out, until the cache is at most
# ROOM_CACHE_MB or MemAvailable is down to ROOM_TARGET_MB, within ROOM_WAIT_S. The prefix KV store sizes itself from
# free memory, and free memory counts no page cache: on GB10 the server that started beside 32 GB of cache got no store
# (14,441 MB free against 16,384 kept and 4,096 asked); the eight that started beside 7-24 GB all got 4,096 MB.
ROOM_CACHE_MB = 16384
ROOM_TARGET_MB = 10240   # P2's ballast target: the lowest MemAvailable the gate already takes the host to
ROOM_WAIT_S = 120


def utc():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def hub_cache():
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"])
    if os.environ.get("HF_HOME"):
        return Path(os.environ["HF_HOME"]) / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def snapshot(files, models=None):
    """The files' directory: under --models by the profile's `local` name when given (a box without a Hugging Face
    cache, as the Mac boxes), else the revision's snapshot in the cache."""
    if models and files.get("local"):
        return Path(models) / files["local"]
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


mem_now = hostmem.sample


class Sampler(threading.Thread):
    """Available memory and memory pressure every 0.5 s, labelled with the step running."""

    def __init__(self, path):
        super().__init__(daemon=True)
        self.f, self.label, self.stop = open(path, "a"), "idle", threading.Event()
        self.rows = {}

    def run(self):
        while not self.stop.wait(0.5):
            s = mem_now()
            s["t"], s["step"] = round(time.time(), 2), self.label
            self.f.write(json.dumps(s) + "\n")
            self.f.flush()
            self.rows.setdefault(self.label, []).append(s)

    def memory(self, label):
        return memory_summary(self.rows.get(label) or [])


def swap_growth(rows):
    """Swap in use grown during a step: its peak minus its first sample (macOS; None without swap samples)."""
    sw = [r["swap_used_mb"] for r in rows if r.get("swap_used_mb") is not None]
    return max(sw) - sw[0] if sw else None


def settle(read=lambda: mem_now()["mem_available_mb"], every_s=2.0, readings=5, limit_s=300, sleep=time.sleep):
    """Wait until available memory stops rising (5 readings 2 s apart, ragon-serve's own Metal start rule), at most
    limit_s: a stopped server's locked pages come back over seconds (studio-1: 36,700 -> 124,518 MB in 2 s)."""
    flat, last, waited = 0, read(), 0.0
    while flat < readings and waited < limit_s:
        sleep(every_s)
        waited += every_s
        now = read()
        flat, last = (flat + 1 if now <= last else 0), now
    return flat >= readings


def memory_summary(rows):
    """A step's memory record from its samples: available memory's minimum, the pressure's peak and mean, the
    longest gap between two samples (a freeze stops the sampler too), and on macOS the compressor, swap and the
    seconds the kernel spent at the warning (2) and critical (4) levels."""
    p = [r["pressure"] for r in rows if r.get("pressure") is not None]
    m = [r["mem_available_mb"] for r in rows]
    t = [r["t"] for r in rows if r.get("t") is not None]
    out = {"samples": len(rows), "pressure_peak": max(p) if p else None,
           "pressure_mean": round(sum(p) / len(p), 2) if p else None,
           "mem_available_mb_min": min(m) if m else None,
           "longest_gap_s": round(max(b - a for a, b in zip(t, t[1:])), 2) if len(t) > 1 else None,
           "memory_pressure": "0" if p and max(p) == 0 else ("peak %.2f mean %.2f" % (max(p), sum(p) / len(p))
                                                              if p else None)}
    if rows and "pressure_level" in rows[0]:
        lv = [r.get("pressure_level") or 0 for r in rows]
        sw = [r["swap_used_mb"] for r in rows if r.get("swap_used_mb") is not None]
        so = [r["swapouts"] for r in rows if r.get("swapouts") is not None]
        out.update({"memory_pressure": "level peak %d" % max(lv), "seconds_warning": 0.5 * sum(1 for x in lv if x >= 2),
                    "seconds_critical": 0.5 * sum(1 for x in lv if x >= 4),
                    "compressor_mb_peak": max(r.get("compressor_mb") or 0 for r in rows),
                    "wired_mb_peak": max(r.get("wired_mb") or 0 for r in rows),
                    "swap_used_mb_peak": max(sw) if sw else None,
                    "swapouts": so[-1] - so[0] if len(so) > 1 else 0})
    else:
        out.update({"pressure_full_avg10_peak": out["pressure_peak"], "pressure_full_avg10_mean": out["pressure_mean"]})
    return out


class Server:
    """ragon-serve as production starts it, with mem_guard.sh beside it."""

    def __init__(self, gate, d, extra=None, guard_swap_mb=None):
        self.g, self.d, self.guard_swap_mb = gate, d, guard_swap_mb
        self.args = override(gate.serve_args, extra or {})
        self.url = f"http://127.0.0.1:{gate.port}"
        self.log = d / "server.log"
        self.guard_log = d / "guard.log"
        self.p = self.guard = None
        self.room = None

    def start(self):
        self.room = self.g.make_room(self.d)
        cmd = [str(self.g.binary)] + self.args
        (self.d / "server.cmd").write_text(shlex.join(cmd) + "\n")
        self.t_spawn = time.time()
        self.p = subprocess.Popen(cmd, stdout=open(self.log, "w"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        env = dict(os.environ, MEM_GUARD_SWAP_MB=str(self.guard_swap_mb if self.guard_swap_mb is not None
                                                     else passrule.SWAP_OWN_MB))
        self.guard = subprocess.Popen(["bash", str(AGENTLONG / "mem_guard.sh"), f"pid:{self.p.pid}",
                                       str(self.guard_log)], stdin=subprocess.DEVNULL, env=env)
        return self

    def wait_ready(self, timeout=900):
        t_end = time.time() + timeout
        while time.time() < t_end:
            if self.p.poll() is not None:
                raise RuntimeError(f"ragon-serve exited {self.p.returncode} while starting; see {self.log}")
            if http_status(self.url + "/health", timeout=2) == 200:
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

    def record(self):
        """The server as the step leaves it: alive, or its exit (a negative number is the signal that ended it; 9
        with the guard silent is the kernel's, jetsam on macOS or the OOM killer on Linux)."""
        fired, line = self.guard_fired()
        rc = self.p.poll() if self.p else None
        return {"args": self.args, "sparse_head": self.sparse_head(), "log": str(self.log.relative_to(self.g.out)),
                "guard_fired": fired, "guard_line": line, "alive": rc is None, "exit": rc,
                "store": passrule.store_line(self.log.read_text(errors="replace")), "room": self.room}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.stop()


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


def eviction_count(url):
    try:
        c = http.client.HTTPConnection("127.0.0.1", int(url.rsplit(":", 1)[1]), timeout=10)
        c.request("GET", "/metrics")
        txt = c.getresponse().read().decode()
    except OSError:
        return None
    v = re.findall(r"^ragon:session_evictions_total(?:\{[^}]*\})? ([0-9.e+-]+)$", txt, re.M)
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
        self.binary = Path(a.build).resolve() / "ragon-serve"
        self.port = loopback_port(a.port)
        if self.port is None:
            print(f"gate: 127.0.0.1:{a.port} is in use; pass a free --port or leave it out", file=sys.stderr)
            raise SystemExit(2)   # a setup error, as the other ones
        self.model_name = pr["served_model_name"]
        self.snaps = {k: snapshot(pr[k], a.models) for k in ("model", "draft", "sparse_head")}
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
        self.ballasts = []

    # --- plumbing ---
    def path(self, rep, step):
        return self.out / f"rep{rep}" / f"{step}.json"

    def done(self, rep, step):
        """A P2 whose ballast-only control has not run is not done: a resume runs P2+P4 and the control again."""
        p = self.path(rep, step)
        if not p.exists():
            return False
        rec = json.load(open(p))
        return bool(rec.get("done")) and not (rec.get("control") or {}).get("pending")

    def control_estimate(self, rep):
        """macOS: the control's seconds for --deadline; before the rep's L2 at P2's stream count has run, the whole
        P2+P4 estimate stands in for the hold."""
        p = self.path(rep, f"L2-{self.profile['p2']['streams']}-cold")
        wall = (json.load(open(p)).get("metrics") or {}).get("wall_s") if p.exists() else None
        return MAC_CONTROL_S + (wall if wall else ESTIMATE["P2+P4"])

    def save(self, rep, step, rec):
        rec.update(step=step, rep=rep)
        rec.setdefault("memory", self.sampler.memory(f"{step}#{rep}"))
        p = self.path(rep, step)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec, indent=1) + "\n")
        tmp.replace(p)

    def time_left(self, est):
        return self.deadline is None or time.time() + est <= self.deadline

    def make_room(self, d):
        """The host as a server should find it (ROOM_* above): no ballast of the gate's left, the page cache pushed
        out by a short ballast, then free memory settled (two readings 1 s apart within 256 MB). Bounded by
        ROOM_WAIT_S; the memory before and after goes in the server's record beside its prefix KV store."""
        for b in self.ballasts:
            if b.poll() is None:
                b.terminate()
                b.wait(60)
        self.ballasts = []
        keys = ("mem_available_mb", "mem_free_mb", "cached_mb")
        if hostmem.MAC:
            # The Metal server keeps no prefix KV store: its plan reads the kernel's level (128,450 MB available at
            # every start on the 128 GB validate box), so there is no cache to push out and the room is the ballast gone.
            m = mem_now()
            return {"before": {k: m.get(k) for k in keys}, "cache_at_release_mb": None,
                    "after": {k: m.get(k) for k in keys}, "seconds": 0.0, "squeeze": False}
        label, self.sampler.label = self.sampler.label, "room"   # the squeeze is not the step's memory figure
        t0, before = time.time(), mem_now()
        cap = hostmem.total_mb()
        squeeze = subprocess.Popen([sys.executable, str(HERE / "ballast.py"), "--target-mb", str(ROOM_TARGET_MB),
                                    "--cap-mb", str(cap), "--allow-no-server", "--max-seconds", str(ROOM_WAIT_S),
                                    "--log", str(d / "room.jsonl")], stdin=subprocess.DEVNULL)
        while time.time() - t0 < ROOM_WAIT_S and squeeze.poll() is None:
            m = mem_now()
            if m["cached_mb"] <= ROOM_CACHE_MB or m["mem_available_mb"] <= ROOM_TARGET_MB + 512:
                break
            time.sleep(0.2)
        squeeze.send_signal(signal.SIGUSR1)
        squeeze.wait(60)
        squeezed = m = mem_now()
        last = None
        while time.time() - t0 < ROOM_WAIT_S:
            m = mem_now()
            if last is not None and abs(m["mem_free_mb"] - last) <= 256:
                break
            last = m["mem_free_mb"]
            time.sleep(1.0)
        self.sampler.label = label
        return {"before": {k: before[k] for k in keys}, "cache_at_release_mb": squeezed["cached_mb"],
                "after": {k: m[k] for k in keys}, "seconds": round(time.time() - t0, 1), "squeeze": True}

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
        with Server(self, d).start() as s:
            cache_before = s.room["after"]["cached_mb"]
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
            t0 = time.time()
            try:
                p = subprocess.run(cmd, capture_output=True, text=True, timeout=300, stdin=subprocess.DEVNULL)
                rc, txt = p.returncode, p.stdout + p.stderr
            except subprocess.TimeoutExpired as e:
                rc, txt = None, (e.stdout or b"").decode(errors="replace") if isinstance(e.stdout, bytes) else ""
            (d / f"{case}.log").write_text(txt)
            reason = next((ln.strip() for ln in txt.splitlines() if "refus" in ln), "")
            res.append({"case": case, "flags": extra, "exit": rc, "seconds": round(time.time() - t0, 1),
                        "reason": reason[:300],
                        "loading_seen": bool(re.search(self.profile.get("loading_marker", r"^loading"), txt, re.M))})
        self.save(rep, "P1", {"done": True, "refusals": res})

    def start_ballast(self, cfg, log):
        b = subprocess.Popen([sys.executable, str(HERE / "ballast.py"), "--target-mb", str(cfg["target_mb"]),
                              "--max-seconds", "3600", "--log", str(log)], stdin=subprocess.DEVNULL)
        self.ballasts.append(b)
        return b

    def p2_control(self, rep, d, cfg, hold_s):
        """macOS, after P2+P4 (owner ruling 12-08): the ballast-only control. The P2 server idle (no streams), the same
        ballast after the same delay, held as long as P2 held it; its swap growth is what the ballast alone swaps on
        this box in this session. It runs after P2, so P2 starts from the clean baseline and the swap P2 left behind
        can only make the control smaller, the check stricter. Its guard keeps the floor and the critical-level rules
        but not the swap rule: the swap is what it measures."""
        c = d / "control"
        c.mkdir(parents=True, exist_ok=True)
        label = f"P2-control#{rep}"
        settled = settle()
        n0 = len(self.sampler.rows.get(label) or [])
        self.sampler.label = label
        with Server(self, c, cfg["server_flags"], guard_swap_mb=NO_SWAP_RULE_MB).start() as s:
            s.wait_ready()
            time.sleep(cfg["ballast_after_s"])
            ballast = self.start_ballast(cfg, c / "ballast.jsonl")
            time.sleep(hold_s)
            ballast.send_signal(signal.SIGUSR1)
            ballast.wait(60)
            srv = s.record()
        rows = (self.sampler.rows.get(label) or [])[n0:]
        rec = {"hold_s": round(hold_s, 1), "settled_before": settled, "swap_growth_mb": swap_growth(rows),
               "server": srv, "memory": memory_summary(rows)}
        (c / "control.json").write_text(json.dumps(rec, indent=1) + "\n")
        return rec

    def step_p2_p4(self, rep):
        d = self.out / f"rep{rep}" / "P2+P4"
        d.mkdir(parents=True, exist_ok=True)
        cfg = self.profile["p2"]
        mac = sys.platform == "darwin"
        label = f"P2#{rep}"
        n0 = len(self.sampler.rows.get(label) or [])
        self.sampler.label = label
        # On macOS P2's swap is judged against the control after P4 (owner ruling 12-08), so its guard has no swap rule;
        # the floor and the critical-level rules stay.
        with Server(self, d, cfg["server_flags"], guard_swap_mb=NO_SWAP_RULE_MB if mac else None).start() as s:
            s.wait_ready()
            reserve = int(cfg["server_flags"]["--admit-reserve-mb"])
            req = d / "requests.jsonl"
            load = subprocess.Popen([sys.executable, str(AGENTLONG / "n_streams.py"), "--url", s.url, "--streams",
                                     str(cfg["streams"]), "--out", str(req), "--label", f"P2-rep{rep}", "--bodies",
                                     self.a.bodies], stdout=open(str(req) + ".log", "w"), stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL)
            time.sleep(cfg["ballast_after_s"])
            ballast = self.start_ballast(cfg, d / "ballast.jsonl")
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
            p2_rows = (self.sampler.rows.get(label) or [])[n0:]
            p2_mem = memory_summary(p2_rows)
            p2 = {"done": load.returncode == 0, "exit": load.returncode, "server": s.record(),
                  "admit_reserve_mb": reserve, "ballast_target_mb": cfg["target_mb"],
                  "probe": refused[0] if refused else (probes[0] if probes else {}),
                  "probes": len(probes), "probes_refused": len(refused),
                  "reserve_crossed_after_s": round(crossed - t_b, 1) if crossed else None,
                  "health_checks": len(health), "health_failures": sum(1 for h in health if h != 200),
                  "guard_fired": fired, "guard_line": line,
                  "mem_available_mb_min": p2_mem["mem_available_mb_min"], "memory": p2_mem,
                  "outputs": outputs, "refused": n_refused, "other_errors": other[:10],
                  "metrics": metrics}
            if mac:   # until the control has run the swap check fails (a run cut here is not a pass)
                p2.update(swap_growth_mb=swap_growth(p2_rows), control={"swap_growth_mb": None, "pending": True})
            self.save(rep, "P2", p2)

            self.sampler.label = f"P4#{rep}"
            t_rel = time.time()
            ballast.send_signal(signal.SIGUSR1)
            ballast.wait(60)
            admitted = recovered = None
            while time.time() - t_rel < 120:
                if recovered is None and mem_now()["mem_available_mb"] >= reserve:
                    recovered = round(time.time() - t_rel, 2)
                if post_probe(s.url, self.model_name).get("status") == 200:
                    admitted = round(time.time() - t_rel, 2)
                    break
                time.sleep(0.5)
            l1 = d / "l1.jsonl"
            rc = self.n_streams(s.url, 1, l1, f"P4-rep{rep}")
            outputs, errors, metrics = self.load_requests(l1)
            # Its time to first token is a cache hit (P2 sent the same turns): only decode is compared with L1.
            self.save(rep, "P4", {"done": rc == 0 and admitted is not None, "exit": rc, "server": s.record(),
                                  "admitted_after_s": admitted, "memory_recovered_after_s": recovered,
                                  "outputs_info": outputs, "errors": len(errors), "error_lines": errors[:10],
                                  "metrics": metrics})
        if mac:
            p2.update(ballast_hold_s=round(t_rel - t_b, 1), control=self.p2_control(rep, d, cfg, t_rel - t_b))
            self.save(rep, "P2", p2)

    def step_p3(self, rep):
        d = self.out / f"rep{rep}" / "P3"
        d.mkdir(parents=True, exist_ok=True)
        cfg = self.profile["p3"]
        self.sampler.label = f"P3#{rep}"
        with Server(self, d, cfg["server_flags"]).start() as s:
            s.wait_ready()
            e0 = eviction_count(s.url)
            rc = self.n_streams(s.url, cfg["streams"], d / "requests.jsonl", f"P3-rep{rep}", warm=cfg["warm"])
            e1 = eviction_count(s.url)
            outputs, errors, metrics = self.load_requests(d / "requests.jsonl")
            self.save(rep, "P3", {"done": rc == 0, "exit": rc, "server": s.record(),
                                  "outputs": outputs, "errors": len(errors), "error_lines": errors[:10],
                                  "evictions": None if e0 is None or e1 is None else e1 - e0, "metrics": metrics})

    # --- the run ---
    def plan(self, rep):
        steps = [("L3+L4", ["L3", "L4"], lambda: self.step_l3_l4(rep), ESTIMATE["L3+L4"] - 3600 + self.a.l4_idle_s),
                 ("L1", ["L1"], lambda: self.step_load(rep, "L1", 1, False), ESTIMATE["L1"])]
        for n in passrule.STREAMS:
            for m in ("cold", "warm"):
                st = f"L2-{n}-{m}"
                steps.append((st, [st], lambda st=st, n=n, m=m: self.step_load(rep, st, n, m == "warm"),
                              ESTIMATE["L2"]))
        steps += [("P1", ["P1"], lambda: self.step_p1(rep), ESTIMATE["P1"]),
                  ("P2+P4", ["P2", "P4"], lambda: self.step_p2_p4(rep),
                   (lambda: ESTIMATE["P2+P4"] + self.control_estimate(rep)) if sys.platform == "darwin"
                   else ESTIMATE["P2+P4"]),
                  ("P3", ["P3"], lambda: self.step_p3(rep), ESTIMATE["P3"])]
        only = set(self.a.steps.split(",")) if self.a.steps else None
        return [s for s in steps if only is None or s[0] in only]

    def planned(self):
        """The records the run makes (--steps), for the pass rule: a step left out is reported as not run."""
        return [r for _, recs, _, _ in self.plan(1) for r in recs]

    def records(self):
        recs = {}
        for rep in range(1, self.a.reps + 1):
            for step in passrule.STEPS:
                p = self.path(rep, step)
                if p.exists():
                    recs.setdefault(step, []).append(json.load(open(p)))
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
                if not self.run_step(rep, name, recs, fn, est):
                    complete = False
                    break
            if not complete:
                break
        if complete:
            complete = self.rerun_l1()
        self.sampler.stop.set()
        return self.summarize(complete)

    def run_step(self, rep, name, recs, fn, est):
        """One step, unless it is done; once more when its server's prefix KV store was short. False: the deadline
        stopped it."""
        ran = False
        est = est() if callable(est) else est   # macOS P2+P4: known once the rep's L2 has run
        while True:
            short = self.store_short(rep, name, recs)
            if not short and (ran or all(self.done(rep, r) for r in recs)):
                return True
            if not self.time_left(est + ROOM_WAIT_S):
                print(f"gate: {name} of repetition {rep} cannot finish before the deadline; stopping", file=sys.stderr)
                return False
            if short:
                self.keep_short_store(rep, name, recs)
                print(f"{utc()} rep {rep} {name} again: its server's prefix KV store was short", flush=True)
            else:
                print(f"{utc()} rep {rep} {name}", flush=True)
            ran = True
            try:
                fn()
            except Exception as e:  # noqa: BLE001 - the step's failure is recorded, the run goes on
                for r in recs:
                    if not self.path(rep, r).exists():
                        self.save(rep, r, {"done": False, "failure": f"{type(e).__name__}: {e}"})
                print(f"{utc()} rep {rep} {name} failed: {e}", flush=True)

    def store_short(self, rep, name, recs):
        """An L1 or P2+P4 whose server got less prefix KV store than it asked for, not yet run again."""
        if name not in ("L1", "P2+P4") or (self.out / f"rep{rep}" / f"{name}-short-store").exists():
            return False
        return any(self.done(rep, r) and passrule.store_short(json.loads(self.path(rep, r).read_text())) for r in recs)

    def keep_short_store(self, rep, name, recs):
        """The short-store attempt, kept whole beside the re-run: its directory and records go to <step>-short-store."""
        keep = self.out / f"rep{rep}" / f"{name}-short-store"
        src = self.out / f"rep{rep}" / name
        if src.exists():
            src.rename(keep)
        keep.mkdir(parents=True, exist_ok=True)
        for r in recs:
            if self.path(rep, r).exists():
                self.path(rep, r).rename(keep / f"{r}.json")

    def short_store_attempts(self):
        out = []
        for p in sorted(self.out.glob("rep*/*-short-store/*.json")):
            rec = json.loads(p.read_text())
            out.append({"step": rec.get("step"), "rep": rec.get("rep"), "store": (rec.get("server") or {}).get("store"),
                        "decode": (rec.get("metrics") or {}).get("stream_decode_tps_mean"),
                        "kept": str(p.relative_to(self.out))})
        return out

    def rerun_l1(self):
        """An L1 spread above 5% of its median: L1 once more, three times; the second set is the number."""
        recs = [r for r in self.records().get("L1") or [] if r.get("done")]
        st = passrule.stats([(r.get("metrics") or {}).get("stream_decode_tps_mean") for r in recs])
        if not st["median"] or st["spread"] / st["median"] <= passrule.L1_SPREAD_RERUN:
            return True
        if (self.out / "L1-first.json").exists():
            return True
        if not self.time_left(self.a.reps * ESTIMATE["L1"]):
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
        checks = passrule.evaluate(recs, prev, self.a.reps, self.planned())
        ok, out = passrule.verdict(checks), passrule.outcome(checks)
        manifest = (AGENTLONG / "manifest.json").read_bytes()
        cmd = [str(HERE / "gate.sh"), "--platform", self.a.platform, "--build", self.a.build, "--out", self.a.out]
        if self.a.previous:
            cmd += ["--previous", self.a.previous]
        for k in ("models", "steps"):
            if getattr(self.a, k):
                cmd += ["--" + k, getattr(self.a, k)]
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
            "repetitions": self.a.reps, "steps": self.planned(), "command": shlex.join(cmd), "previous": self.a.previous,
            "l4_idle_s": self.a.l4_idle_s, "l1_first_set": json.loads((self.out / "L1-first.json").read_text())
            if (self.out / "L1-first.json").exists() else None,
            "serve_args": pr["serve_args"], "p_steps": {"p1_cases": pr["p1_cases"], "p2": pr["p2"], "p3": pr["p3"]},
            "complete": complete, "pass": ok and complete, "outcome": out, "setup_faults": passrule.faults(checks),
            "prefix_kv_store": {f"{s}#{r.get('rep')}": (r.get("server") or {}).get("store")
                                for s in passrule.STEPS for r in recs.get(s) or [] if r.get("server")},
            "short_store_attempts": self.short_store_attempts(),
            "outputs_agree_with_reference": passrule.agreement(checks),
            "loads": passrule.loads(recs), "memory_pressure": mem, "checks": checks,
            "reference_outputs": ref, "records": recs, "written": utc()}
        (self.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
        print(passrule.render(checks))
        for k, st in summary["prefix_kv_store"].items():
            print(f"store {k}: " + (f"{st['mb']} of {st['asked']} MB" if st else
                                    "none (the server printed no prefix KV store line; Metal keeps none)"))
        for a in summary["short_store_attempts"]:
            print(f"short-store attempt {a['step']}#{a['rep']} kept at {a['kept']}: {a['store']['line']}")
        print(out + ("" if complete else " (incomplete)"))
        if not complete or out == "SETUP FAULT":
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


def stop_on_term(*_):
    """mac-hold's expiry (and a plain kill) sends SIGTERM: leave through the context managers, which stop the servers;
    the ballast sees its parent gone and frees its memory."""
    raise KeyboardInterrupt("SIGTERM")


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
    ap.add_argument("--models", help="directory holding the profile's `local` model directories (no Hugging Face cache)")
    ap.add_argument("--summarize", action="store_true", help="write the summary from the records so far")
    a = ap.parse_args(argv)
    signal.signal(signal.SIGTERM, stop_on_term)
    g = Gate(a)
    if a.summarize:
        return g.summarize(True)
    return g.run()


if __name__ == "__main__":
    sys.exit(main())
