#!/usr/bin/env python3
"""Greedy reference capture of z-ai/glm-5.3-flash through the local proxy (proxy.py).

usage: capture.py <prompts.jsonl> <out dir> [--repeats 3] [--efforts low,high] [--providers p1,p2]
                  [--max-tokens-low 2048] [--max-tokens-high 4096] [--lanes 2] [--only-class X] [--check]
Raw responses go to <out>/<provider tag>/<effort>/<prompt id>.r<k>.json; a call already stored is skipped,
so the run resumes after a stop. --check sends each prompt once with a tiny max_tokens and only compares
the provider's prompt token count with the local rendering.
"""
import argparse
import json
import queue
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

PROXY = "http://127.0.0.1:18931"
TAG = {"pareto-inference/nvfp4": "pareto", "coreweave/nvfp4": "coreweave"}
SEED = 1234


def request_body(p, effort, provider, max_tokens):
    b = {"model": "z-ai/glm-5.3-flash", "messages": p["messages"], "temperature": 0, "top_p": 1, "seed": SEED,
         "max_tokens": max_tokens, "reasoning": {"effort": effort}, "logprobs": True,
         # CoreWeave's backend refuses top-k logprobs ("logprobs >= 1"): chosen-token logprobs only there
         "top_logprobs": 20 if provider == "pareto-inference/nvfp4" else 0}
    if p.get("tools"):
        b["tools"] = p["tools"]
        b["tool_choice"] = p["tool_choice"]
    return b


def post(provider, body):
    r = urllib.request.Request(PROXY + "/v1/chat/completions", data=json.dumps(body).encode(), method="POST",
                               headers={"Content-Type": "application/json", "X-Proxy-Provider": provider})
    try:
        with urllib.request.urlopen(r, timeout=900) as f:
            return 200, json.loads(f.read())
    except urllib.error.HTTPError as e:
        return e.code, {"error": e.read().decode("utf-8", "replace")[:600]}
    except OSError as e:
        return 0, {"error": f"{type(e).__name__}"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prompts")
    ap.add_argument("out")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--efforts", default="low,high")
    ap.add_argument("--providers", default="pareto-inference/nvfp4,coreweave/nvfp4")
    ap.add_argument("--max-tokens-low", type=int, default=2048)
    ap.add_argument("--max-tokens-high", type=int, default=4096)
    ap.add_argument("--lanes", type=int, default=2, help="concurrent calls per provider")
    ap.add_argument("--only-class")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    prompts = [json.loads(l) for l in open(a.prompts)]
    if a.only_class:
        prompts = [p for p in prompts if p["class"] == a.only_class]
    out = Path(a.out)
    efforts = a.efforts.split(",")
    providers = a.providers.split(",")
    repeats = 1 if a.check else a.repeats
    queues = {prov: queue.Queue() for prov in providers}
    # repeat-major order: the three repeats of one prompt are spread over the run, not back to back
    for k in range(repeats):
        for eff in efforts[:1] if a.check else efforts:
            for p in prompts:
                for prov in providers:
                    path = out / ("check" if a.check else "") / TAG[prov] / eff / f"{p['id']}.r{k}.json"
                    if not path.exists():
                        queues[prov].put((p, eff, k, path))
    log = open(out / ("check.log" if a.check else "capture.log"), "a")
    lock = threading.Lock()
    stop = threading.Event()

    def worker(prov):
        q = queues[prov]
        while not stop.is_set():
            try:
                p, eff, k, path = q.get_nowait()
            except queue.Empty:
                return
            mt = 16 if a.check else (a.max_tokens_low if eff == "low" else a.max_tokens_high)
            body = request_body(p, eff, prov, mt)
            for attempt in range(4):
                t0 = time.time()
                code, ans = post(prov, body)
                if code == 200 or code in (400, 402, 404):
                    break
                time.sleep(20 * (attempt + 1))
            rec = {"prompt_id": p["id"], "class": p["class"], "effort": eff, "repeat": k, "provider_req": prov,
                   "request": {x: body[x] for x in body if x not in ("messages", "tools")},
                   "http": code, "elapsed_s": round(time.time() - t0, 2),
                   "local_prompt_tokens": p["render"][eff]["n_tokens"], "response": ans}
            with lock:
                if code == 200:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(json.dumps(rec))
                pt = (ans.get("usage") or {}).get("prompt_tokens") if code == 200 else None
                log.write(json.dumps({"ts": time.strftime("%H:%M:%S"), "id": p["id"], "eff": eff, "k": k,
                                      "prov": TAG[prov], "http": code, "pt": pt,
                                      "local": p["render"][eff]["n_tokens"],
                                      "err": None if code == 200 else str(ans.get("error"))[:200]}) + "\n")
                log.flush()
                if code == 402:
                    stop.set()

    threads = [threading.Thread(target=worker, args=(prov,)) for prov in providers for _ in range(a.lanes)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print("done", "budget stop" if stop.is_set() else "")


if __name__ == "__main__":
    main()
