#!/usr/bin/env bash
# est_minutes=5
# runs/5991.sh SERVER MODEL_DIR: every answer of the Metal server names the model it serves, not the request's text.
# SERVER is a finished Metal build's ragon-serve of this commit, MODEL_DIR the checkpoint. The script starts the server on
# a free loopback port with one conversation of 4096 tokens and ends it. It asks chat, completions and responses, streamed
# and not, with no name, the served one, an unknown one and one in other letters. It does not prove that an unknown name
# is refused: such a name is answered.
set -u
from=$PWD
cd "$(dirname "$0")/.." || exit 1
head=$(git rev-parse HEAD)
result=FAIL
(cd "$from" && python3 - "${1:-}" "${2:-}") <<'PY' && result=PASS
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

SERVED = "runs-5991/Served-Model"
server, model = sys.argv[1:]
if not os.access(server, os.X_OK) or not os.path.isdir(model):
    sys.exit("runs/5991.sh: name the built ragon-serve and the model's directory")


def names(value):
    if isinstance(value, list):
        return [name for item in value for name in names(item)]
    if not isinstance(value, dict):
        return []
    return ([value["model"]] if "model" in value else []) + names(list(value.values()))


def answered(url, path, body):
    """The model names in the answer; a refusal raises."""
    request = urllib.request.Request(url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=300) as reply:
        text = reply.read().decode()
    if not body["stream"]:
        return names(json.loads(text))
    data = [line[6:] for line in text.splitlines() if line.startswith("data: ")]
    return names([json.loads(item) for item in data if item != "[DONE]"])


def check(url):
    user = [{"role": "user", "content": "Reply with ready."}]
    routes = {"/v1/chat/completions": {"messages": user, "max_tokens": 8}, "/v1/completions": {"prompt": "Ready", "max_tokens": 8},
              "/v1/responses": {"input": "Reply with ready.", "max_output_tokens": 16}}
    wrong = 0
    for path, body in routes.items():
        for stream in (False, True):
            for asked in ({}, {"model": SERVED}, {"model": "made-up-tour-model"}, {"model": SERVED.lower()}):
                got = answered(url, path, {**body, **asked, "stream": stream})
                right = bool(got) and set(got) == {SERVED}
                wrong += not right
                print("ok  " if right else "FAIL", path, f"stream={stream} asked={asked.get('model')} named={sorted(set(got))}")
    return wrong


with socket.socket() as free:
    free.bind(("127.0.0.1", 0))
    port = free.getsockname()[1]
url = f"http://127.0.0.1:{port}"
with tempfile.TemporaryFile("w+") as log:
    process = subprocess.Popen([server, "--model", model, "--host", "127.0.0.1", "--port", str(port), "--sessions", "1",
                                "--max-context", "4096", "--served-model-name", SERVED], stdout=log, stderr=log)
    try:
        end = time.monotonic() + 600
        while True:
            try:
                urllib.request.urlopen(url + "/v1/models", timeout=5).close()
                break
            except OSError:
                if process.poll() is not None or time.monotonic() > end:
                    log.seek(0)
                    sys.exit("runs/5991.sh: the server did not start\n" + log.read()[-2000:])
                time.sleep(1)
        sys.exit(1 if check(url) else 0)
    finally:
        process.terminate()
        process.wait()
PY
[[ -n $head ]] && git diff --quiet HEAD || { echo "runs/5991.sh: not a clean checkout of a commit" >&2; result=FAIL; }
[[ $(uname -s) == Darwin ]] && platform=mac || platform=$(uname -s)
printf 'RUN-RESULT issue=5991 result=%s platform=%s head=%s needs=model\n' "$result" "$platform" "$head"
[[ $result == PASS ]]
