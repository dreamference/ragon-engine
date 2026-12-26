"""What one box of the advisor pair does for the night (docs/advisor-pair-night.md).

advisor_pair_night.py sends this file to `python -` on the box, with one request behind it, so nothing has to be copied
there. Each action prints one JSON object. The paths in a request are the box's own.
"""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

WINDOWS = os.name == "nt"
SERVICE, RULES = "RagonAdvisor", "Ragon-Advisor*"
PROGRAM = "ragon-advisor-packed.exe"


def powershell(text):
    done = subprocess.run(["powershell", "-NoProfile", "-Command", "$ErrorActionPreference = 'Stop'; " + text],
                          stdin=subprocess.DEVNULL, capture_output=True, text=True, check=True)  # fmt: skip
    return done.stdout.strip()


def run(argv, env=None, given="", timeout=600, cwd=None):
    """One command to its end. A command that is out of time is ended here, on the box, and has no exit code."""
    began = time.monotonic()
    made = {**os.environ, "PYTHONIOENCODING": "utf-8", **(env or {})}
    with subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=made, cwd=cwd) as child:
        try:
            out, err = child.communicate(given.encode(), timeout)
            code = child.returncode
        except subprocess.TimeoutExpired:
            child.kill()
            (out, err), code = child.communicate(), None
    return {"exit": code, "out": out.decode(errors="replace"), "err": err.decode(errors="replace")[-4000:],
            "seconds": round(time.monotonic() - began, 3)}  # fmt: skip


def lock(path, label):
    """The box's lane lock: a folder, which only one caller can make."""
    try:
        os.mkdir(path)
    except FileExistsError:
        return {"taken": True}
    (Path(path) / "label.txt").write_text(label)
    return {"taken": False}


def unlock(path, label):
    ours = (Path(path) / "label.txt").read_text().strip() == label
    if ours:
        shutil.rmtree(path)
    return {"released": ours}


def key(work, name):
    """A key for the link probe alone, in the night's own folder."""
    folder = Path(work)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    if not path.exists():
        subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", name, "-f", str(path)], stdin=subprocess.DEVNULL, check=True)
    return {"public": path.with_name(name + ".pub").read_text()}


def write(path, text):
    Path(path).write_text(text, encoding="utf-8", newline="\n")
    return {}


def hold(argv, until, timeout):
    """Runs a command until the file `until` is there. Its first line is passed on: it says that it is ready."""
    child = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(json.dumps({"ready": child.stdout.readline()}), flush=True)
    end = time.monotonic() + timeout
    while child.poll() is None and not Path(until).exists() and time.monotonic() < end:
        time.sleep(0.2)
    early = child.poll()
    child.kill()
    return {"ended_early": early, "rest": child.communicate()[0]}


def interface(address):
    """The adapter that has the address: its name, its rate and what it is made of."""
    if not WINDOWS:
        raise SystemExit("interface: only on Windows; a stand-in brings its own")
    text = powershell(f"Get-NetIPAddress -IPAddress '{address}' | Get-NetAdapter | "
                      "Select-Object Name,InterfaceDescription,@{n='bps';e={[int64]$_.TransmitLinkSpeed}},@{n='medium';e={\"$($_.PhysicalMediaType)\"}} | ConvertTo-Json -Compress")  # fmt: skip
    return json.loads(text)


def wait_status(status, timeout, code, text):
    """Asks the product until its status ends with `code` and says `text`, every two seconds."""
    end = time.monotonic() + timeout
    while ((said := run(status, timeout=120))["exit"] != code or text not in said["out"]) and time.monotonic() < end:
        time.sleep(2)
    return said


def ask(url, body, timeout):
    request = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    began = time.monotonic()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as reply:
            status, text = reply.status, reply.read().decode()
    except urllib.error.HTTPError as error:
        status, text = error.code, error.read().decode()
    except OSError as error:
        status, text = None, str(error)
    return {"status": status, "body": text, "seconds": round(time.monotonic() - began, 3)}


def processes(program):
    """The ids of the running copies of exactly this program."""
    if WINDOWS:
        found = powershell(f"Get-CimInstance Win32_Process -Filter \"Name='{Path(program).name}'\" | "
                           "ForEach-Object { \"$($_.ProcessId) $($_.ExecutablePath)\" }").splitlines()  # fmt: skip
        pairs = [line.split(" ", 1) for line in found if line.strip()]
        return [int(pid) for pid, path in pairs if os.path.normcase(path) == os.path.normcase(program)]
    found = []
    for entry in Path("/proc").glob("[0-9]*"):
        try:
            if os.readlink(entry / "exe") == os.path.realpath(program):
                found.append(int(entry.name))
        except OSError:
            pass
    return found


def lose(program):
    """Ends the engine at once, without a goodbye to the other half. Two copies would be somebody else's: refused."""
    pids = processes(program)
    if len(pids) != 1:
        return {"killed": 0, "found": len(pids)}
    if WINDOWS:
        done = subprocess.run(["taskkill", "/F", "/PID", str(pids[0])], stdin=subprocess.DEVNULL, capture_output=True, check=False)
        return {"killed": int(done.returncode == 0), "found": 1}
    os.kill(pids[0], 9)
    return {"killed": 1, "found": 1}


def answer(argv, env, log, jobs, reference, memory, limit, step, timeout):
    """Drives stage 0 over stdin and stdout: the two whole answers, this box's memory while it holds both, and then the
    reference answer again from every place where the pick was another one at a gap that the rule allows.
    """
    log = Path(log)
    end = time.monotonic() + timeout
    with log.open("wb") as errors:
        child = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errors, env={**os.environ, **env})
        said = {"answers": [], "rounds": [], "states": [], "memory": None}

        def told(job):
            child.stdin.write(json.dumps(job).encode() + b"\n")
            child.stdin.flush()
            while line := child.stdout.readline():
                got = json.loads(line)
                if "state" not in got:
                    return got
                said["states"].append(got)
            raise EOFError("the engine ended")

        guard = threading.Timer(timeout, child.kill)
        guard.start()  # a read has no limit of its own
        try:
            for job in jobs:
                said["answers"].append(told(job))
            said["memory"] = run(memory["argv"], memory["env"])
            ids, gaps, prompt = reference["ids"], reference["gaps"], jobs[0]["tokens"]
            at = 0
            while at < len(ids) and time.monotonic() < end:
                got = told({"id": f"from {at}", "tokens": prompt + ids[:at], "max_new": min(step, len(ids) - at)})
                picks = got.get("ids", [])
                same = next((i for i, (a, b) in enumerate(zip(picks, ids[at:], strict=False)) if a != b), len(picks))
                said["rounds"].append({"at": at, "ids": picks, "why": got.get("why")})
                at += same
                if same < len(picks):
                    if gaps[at] > limit:
                        break
                    at += 1
                elif not same:
                    break
        except (EOFError, OSError, ValueError) as error:
            said["failed"] = str(error)
        try:
            child.stdin.close()
            said["exit"] = child.wait(120)
        except (OSError, subprocess.TimeoutExpired):
            child.kill()
            said["exit"] = child.wait()
        guard.cancel()
    said["log"] = log.read_text(errors="replace")[-4000:]
    return said


def session_variables(state):
    """What the launcher hands a session: the address and the pairing of a finished setup, and otherwise nothing."""
    try:
        found = json.loads((Path(state) / "state.json").read_text("utf-8"))
        pair = (Path(state) / "link.bind").read_text("utf-8").strip()
    except (OSError, ValueError):
        return {}
    if not (found.get("installed") and found.get("url")):
        return {}
    return {"RAGON_ADVISOR_URL": found["url"], "RAGON_ADVISOR_PAIR": pair}


def hook(argv, state, work, env):
    """The session's hook after the third failed run of one test: where a session asks the advisor by itself."""
    home = Path(work) / f"session-{time.time_ns()}"
    home.mkdir(parents=True)
    lines = [message("make the parser handle empty input")]
    for n in range(3):
        lines += [call(n), failed(n)] + ([patch()] if n < 2 else [])
    rollout = home / "rollout.jsonl"
    rollout.write_text("\n".join(json.dumps({"type": "response_item", "payload": line}) for line in lines), encoding="utf-8")
    given = {"session_id": home.name, "transcript_path": str(rollout), "cwd": str(home), "stop_hook_active": False, "tool_use_id": "c2"}
    variables = {"HOME": str(home), "RAGON_ADVISOR_STATE_DIR": state, **session_variables(state), **env}
    return {**run(argv, variables, json.dumps(given), 300), "asked": "RAGON_ADVISOR_URL" in variables}


def message(text):
    return {"type": "message", "role": "user", "content": [{"type": "input_text", "text": text}]}


def call(n):
    return {"type": "function_call", "name": "exec_command", "call_id": f"c{n}", "arguments": json.dumps({"cmd": "pytest tests/test_parser.py"})}


def failed(n):
    return {"type": "function_call_output", "call_id": f"c{n}", "output": "Process exited with code 1\nOutput:\nFAILED tests/test_parser.py::test_empty"}


def patch():
    return {"type": "custom_tool_call", "name": "apply_patch", "call_id": "p", "input": "*** Begin Patch\n*** Update File: src/parser.py\n@@\n-a\n+b\n*** End Patch"}


def names(folder):
    """What is in a folder: names and sizes. Left out is what a removal keeps by design: the model, the empty files of the
    two locks, and a record that says that nothing is set up.
    """
    root, found = Path(folder), []
    for path in root.rglob("*"):
        name, size = path.relative_to(root), path.stat().st_size
        kept = name.parts[0] == "model" or (name.name in ("link.lock", "stage.lock") and not size)
        if path.is_file() and not kept and not (str(name) == "state.json" and nothing_set_up(path)):
            found.append(f"{name.as_posix()} {size}")
    return sorted(found)


def nothing_set_up(record):
    said = json.loads(record.read_text("utf-8"))
    return not any(said.get(name) for name in ("installed", "program", "setup_id", "url")) and said.get("half") is None


def snapshot(state, machine, work, config):
    """All that a setup changes on a box, before and after. `system` holds what only Windows has."""
    if WINDOWS:
        system = json.loads(powershell(
            f"@{{service=@(Get-Service | Where-Object Name -EQ '{SERVICE}').Count;"
            f"rules=@(Get-NetFirewallRule | Where-Object Name -Like '{RULES}' | ForEach-Object Name);"
            f"programs=@(Get-CimInstance Win32_Process -Filter \"Name='{PROGRAM}'\").Count}} | ConvertTo-Json -Compress"))  # fmt: skip
    else:
        system = json.loads((Path(machine).parent / "system.json").read_text())
    # Settings can hold secrets: only their digest leaves the box.
    settings = hashlib.sha256(Path(config).read_bytes()).hexdigest() if Path(config).exists() else None
    return {"state": names(state), "machine": names(machine), "work": names(work), "settings": settings, "system": system}


def stage(machine):
    """What setup recorded for the service: the engine's digest and the pack's. The key beside it is not read."""
    found = json.loads((Path(machine) / "link" / "stage.json").read_text("utf-8"))
    return {name: found[name] for name in ("engine", "build", "manifest", "split")}


def turn(settings, work, on):
    """Sets the preview's switch, which is off by itself. The settings as they were are kept in the night's folder."""
    path, kept = Path(settings), Path(work) / "settings.before"
    if not kept.exists():
        kept.write_bytes(path.read_bytes() if path.exists() else b"")
    lines = [line for line in kept.read_text("utf-8").splitlines() if not line.strip().startswith("advisor_windows_pair")]
    at = next((n + 1 for n, line in enumerate(lines) if line.strip() == "[features]"), None)
    if at is None:
        lines.append("[features]")
        at = len(lines)
    lines.insert(at, f"advisor_windows_pair = {str(on).lower()}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {}


def restore(settings, work):
    """The settings as they were. A file that was not there or was empty is deleted."""
    path, kept = Path(settings), Path(work) / "settings.before"
    if kept.exists() and kept.stat().st_size:
        path.write_bytes(kept.read_bytes())
    elif kept.exists():
        path.unlink(missing_ok=True)
    return {"kept": kept.exists()}


def clean(work):
    if Path(work).exists():
        shutil.rmtree(work)
    return {}


ACTIONS = {f.__name__: f for f in (run, lock, unlock, key, write, hold, interface, wait_status, ask, lose, answer, hook, snapshot, stage, turn, restore, clean)}


def main(request):
    print(json.dumps(ACTIONS[request["action"]](**request["with"])), flush=True)


if __name__ == "__main__" and len(sys.argv) > 1:
    main(json.loads(sys.argv[1]))
