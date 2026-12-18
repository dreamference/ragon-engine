#!/usr/bin/env python3
"""Local proxy for the reference capture of z-ai/glm-5.3-flash.

- The OpenRouter key is read ONLY inside this process, kept in memory, never logged or echoed.
- Two providers only (header X-Proxy-Provider): pareto-inference/nvfp4 (pin) and coreweave/nvfp4 (second);
  allow_fallbacks False, so a call is answered by the named provider or fails.
- Request fields are forwarded from a whitelist (logprobs, top_logprobs, seed, tools, tool_choice, reasoning,
  prompt for /completions); max_tokens is NOT raised.
- Hard budget cap (default 4.00 USD, env REF_BUDGET_USD lower only), ledger.jsonl in the work dir, no prompt text.
Endpoints: POST /v1/chat/completions, POST /v1/completions, GET /status.
"""
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ALLOWED_MODEL = "z-ai/glm-5.3-flash"
ALLOWED_PROVIDERS = {"pareto-inference/nvfp4", "coreweave/nvfp4"}
PRICING = {  # USD per token: input, cached input, output (OpenRouter list prices, fallback only)
    "coreweave/nvfp4": (0.00000012, 0.00000002, 0.00000038),
    "pareto-inference/nvfp4": (0.0000000585, 0.0000000156, 0.000000235),
}
HARD_CAP_USD = 4.00
BUDGET_USD = min(HARD_CAP_USD, float(os.environ.get("REF_BUDGET_USD", "4.00")))
KEY_PATH = Path("~/.config/dreamference/advisor/openrouter.key").expanduser()
URLS = {
    "/v1/chat/completions": "https://openrouter.ai/api/v1/chat/completions",
    "/v1/completions": "https://openrouter.ai/api/v1/completions",
}
FORWARD = {
    "messages", "prompt", "temperature", "top_p", "top_k", "min_p", "seed", "max_tokens", "logprobs",
    "top_logprobs", "tools", "tool_choice", "reasoning", "stop", "repetition_penalty", "frequency_penalty",
    "presence_penalty", "include_reasoning", "parallel_tool_calls",
}
RETRY = {408, 429, 500, 502, 503, 504, 520, 522, 524}


class State:
    def __init__(self, work: Path):
        self.work = work
        self.lock = threading.Lock()
        self.ledger = work / "ledger.jsonl"
        self.total = 0.0
        if self.ledger.exists():
            for line in self.ledger.read_text().splitlines():
                if line.strip():
                    self.total += float(json.loads(line).get("cost_usd") or 0.0)
        self._key = KEY_PATH.read_text(encoding="utf-8").strip()
        if not self._key:
            raise SystemExit("empty key file")

    def record(self, row):
        with self.lock:
            self.total += row["cost_usd"]
            row["total_usd"] = round(self.total, 6)
            with self.ledger.open("a") as f:
                f.write(json.dumps(row) + "\n")


class Handler(BaseHTTPRequestHandler):
    server_version = "ref-proxy"

    def log_message(self, fmt, *args):  # no access log: request lines carry nothing useful
        pass

    def _send(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        st = self.server.state
        if self.path == "/status":
            self._send(200, {"cost_usd": round(st.total, 6), "budget_usd": BUDGET_USD,
                             "providers": sorted(ALLOWED_PROVIDERS), "model": ALLOWED_MODEL})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        st = self.server.state
        url = URLS.get(self.path)
        if url is None:
            return self._send(404, {"error": "only /v1/chat/completions and /v1/completions"})
        prov = (self.headers.get("X-Proxy-Provider") or "").strip()
        if prov not in ALLOWED_PROVIDERS:
            return self._send(400, {"error": f"X-Proxy-Provider must be one of {sorted(ALLOWED_PROVIDERS)}"})
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)))
        except ValueError:
            return self._send(400, {"error": "invalid json"})
        if req.get("model") != ALLOWED_MODEL:
            return self._send(400, {"error": f"only {ALLOWED_MODEL}"})
        with st.lock:
            if st.total >= BUDGET_USD:
                return self._send(402, {"error": f"budget cap reached {st.total:.4f}/{BUDGET_USD:.2f} USD"})
        body = {k: v for k, v in req.items() if k in FORWARD}
        body.update({"model": ALLOWED_MODEL, "stream": False, "usage": {"include": True},
                     "provider": {"order": [prov], "allow_fallbacks": False}})
        payload = json.dumps(body).encode()
        if st._key.encode() in payload:
            return self._send(500, {"error": "privacy assertion failed"})
        t0 = time.monotonic()
        ans, code, msg = None, 502, "upstream error"
        for attempt in range(5):
            r = urllib.request.Request(url, data=payload, method="POST", headers={
                "Content-Type": "application/json", "Authorization": f"Bearer {st._key}"})
            try:
                with urllib.request.urlopen(r, timeout=600) as resp:
                    ans = json.loads(resp.read().decode("utf-8", errors="replace"))
                if isinstance(ans, dict) and ans.get("error") and not ans.get("choices"):
                    code, msg, ans = 502, f"upstream error body: {str(ans.get('error'))[:300]}", None
                    time.sleep(2 ** attempt)
                    continue
                break
            except urllib.error.HTTPError as e:
                code, msg = e.code, f"OpenRouter HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:300]}"
                if e.code not in RETRY:
                    break
                time.sleep(2 ** attempt)
            except OSError as e:
                code, msg = 502, f"network error {type(e).__name__}"
                time.sleep(2 ** attempt)
        el = round(time.monotonic() - t0, 3)
        if not isinstance(ans, dict):
            st.record({"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "provider_req": prov,
                       "path": self.path, "ok": False, "code": code, "cost_usd": 0.0, "elapsed_s": el})
            return self._send(code if code >= 400 else 502, {"error": msg.replace(st._key, "<redacted>")})
        u = ans.get("usage") or {}
        p, c = int(u.get("prompt_tokens") or 0), int(u.get("completion_tokens") or 0)
        ca = int((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        cost = u.get("cost")
        if cost is None:
            pi, pc, po = PRICING[prov]
            cost = max(0, p - ca) * pi + ca * pc + c * po
        st.record({"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "provider_req": prov,
                   "provider_served": ans.get("provider"), "path": self.path, "ok": True,
                   "prompt_tokens": p, "cached_tokens": ca, "completion_tokens": c,
                   "cost_usd": round(float(cost), 8), "cost_source": "usage" if u.get("cost") is not None else "list",
                   "elapsed_s": el})
        self._send(200, ans)


def main():
    work = Path(sys.argv[1]).resolve()
    port = int(sys.argv[2]) if len(sys.argv) > 2 else 18931
    work.mkdir(parents=True, exist_ok=True)
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    srv.state = State(work)
    print(f"ref proxy on 127.0.0.1:{port} cap {BUDGET_USD:.2f} USD spent {srv.state.total:.4f}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
