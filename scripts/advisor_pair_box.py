"""What one box of the advisor pair does for the night (docs/advisor-pair-night.md).

Two callers run it. advisor_pair_night.py sends this file to `python -` on the box, with one request behind it, and each action
prints one JSON object. And the box's own scheduler runs the copy in the night's folder every minute:

  advisor_pair_box.py tick FOLDER

The folder's hold.json is the box's own record of the night: whose it is, what was there before, what the kit changed, and when
the controlling host was last heard of. When that is too long ago, or the night's time is up, the box brings itself back.
"""

import base64
import contextlib
import ctypes
import hashlib
import http.client
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import tomllib
from pathlib import Path
from urllib.parse import urlsplit

WINDOWS = os.name == "nt"
if WINDOWS:
    import msvcrt
else:
    import fcntl
SERVICE, RULES = "RagonAdvisor", "Ragon-Advisor*"
PROGRAM = "ragon-advisor-packed.exe"
GUARD = "Ragon-Pair-Night"  # the scheduled task
SWITCH = "advisor_windows_pair"
ENDED_S = 20  # until the programs of the night are gone
CHANGED = ("state", "machine", "system")  # what a setup changes


class Refused(Exception):
    """The box does not do it, and nothing was changed by asking."""


def powershell(text):
    done = subprocess.run(["powershell", "-NoProfile", "-Command", "$ErrorActionPreference = 'Stop'; " + text],
                          stdin=subprocess.DEVNULL, capture_output=True, text=True, check=True, timeout=120)  # fmt: skip
    return done.stdout.strip()


def save(path, value):
    """Whole or not at all, also when the box loses its power."""
    path, new = Path(path), Path(f"{path}.new")
    with new.open("w", encoding="utf-8") as out:
        json.dump(value, out)
        out.flush()
        os.fsync(out.fileno())
    for more in range(50, -1, -1):
        try:
            os.replace(new, path)
            return
        except PermissionError:  # Windows, while another process reads it
            if not more:
                raise
            time.sleep(0.1)


def load(path):
    try:
        return json.loads(Path(path).read_text("utf-8"))
    except FileNotFoundError:
        return None


@contextlib.contextmanager
def alone(work, wait_s=20):
    """One change of the box's record at a time. The lock is the kernel's, so it ends with its process."""
    with (Path(work) / "hold.lock").open("a+b") as held:
        end = time.monotonic() + wait_s
        while True:
            try:
                if WINDOWS:
                    held.seek(0)
                    msvcrt.locking(held.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if time.monotonic() > end:
                    raise Refused("the box is on its way back") from None
                time.sleep(0.1)
        try:
            yield
        finally:
            if WINDOWS:
                held.seek(0)
                msvcrt.locking(held.fileno(), msvcrt.LK_UNLCK, 1)


def hold_of(work):
    return load(Path(work) / "hold.json")


def mine(work, night, states=("held",)):
    """The box's record, if this night still has the box."""
    found = hold_of(work)
    if not found:
        raise Refused("no night has this box")
    if found["night"] != night:
        raise Refused(f"another night has this box: {found['night']}")
    if found["state"] not in states:
        raise Refused(f"the night is over on this box: {found['state']}, {found.get('why', '')}")
    return found


def table():
    """Every process by its id: its parent, when the system made it, and its program. An id is given again, an id with its time is not."""
    if WINDOWS:
        rows = powershell("Get-CimInstance Win32_Process | Where-Object CreationDate | "
                          "ForEach-Object { \"$($_.ProcessId) $($_.ParentProcessId) $($_.CreationDate.ToFileTimeUtc()) $($_.ExecutablePath)\" }").splitlines()  # fmt: skip
        split = [row.split(" ", 3) for row in rows if row.strip()]  # one that is just ending has no path any more
        return {int(pid): {"parent": int(parent), "made": int(made), "program": os.path.normcase(rest[0]) if rest else ""} for pid, parent, made, *rest in split}
    found = {}
    for entry in Path("/proc").glob("[0-9]*"):
        with contextlib.suppress(OSError):
            fields = (entry / "stat").read_text().rsplit(")", 1)[1].split()
            program = ""
            with contextlib.suppress(OSError):
                program = os.readlink(entry / "exe")
            if fields[0] != "Z":
                found[int(entry.name)] = {"parent": int(fields[1]), "made": int(fields[19]), "program": program}
    return found


def boot():
    """Linux counts a process's time from the start of the box, so that start belongs to it. Windows has the date."""
    return "" if WINDOWS else Path("/proc/sys/kernel/random/boot_id").read_text().strip()


def made(child):
    """When the system made a child of this process, as `table` has it."""
    if WINDOWS:
        times = (ctypes.c_ulonglong * 4)()
        if not ctypes.windll.kernel32.GetProcessTimes(ctypes.c_void_p(int(child._handle)), *(ctypes.byref(times, 8 * n) for n in range(4))):  # noqa: SLF001
            raise ctypes.WinError()
        return times[0]
    return int(Path("/proc", str(child.pid), "stat").read_text().rsplit(")", 1)[1].split()[19])


def runs(who, seen):
    """Whether exactly this process, written down as id, start of the box and time, is among those seen. The two ways to read a
    time on Windows, in units of 100 ns, may differ in the last digits: 1 ms is allowed.
    """
    pid, since, at = who
    return pid in seen and since == boot() and abs(seen[pid]["made"] - at) < (10_000 if WINDOWS else 1)


def family(who, seen):
    """The ids of a process and of all that it began, itself first. A child is younger than its parent: else the parent's id was given again."""
    found = [who[0]] if runs(who, seen) else []
    for pid in found:
        found += [child for child, row in seen.items() if row["parent"] == pid and row["made"] >= seen[pid]["made"] and child not in found]
    return found


def end_tree(who):
    """Ends one process, which is proved to be the night's, and what it began."""
    if WINDOWS:
        for pid in family(who, table()):
            subprocess.run(["taskkill", "/F", "/PID", str(pid)], stdin=subprocess.DEVNULL, capture_output=True, check=False, timeout=60)
    elif pids := family(who, table()):
        with contextlib.suppress(OSError):  # a child of ours leads its group, a service's program does not
            os.killpg(pids[0], signal.SIGKILL)
        for pid in pids:
            with contextlib.suppress(OSError):
                os.kill(pid, signal.SIGKILL)


STARTED = {}  # this process's own children, by id: what proves each, and the file that says it
FOLDER = None  # the night's folder, once a request of the night runs


def spawn(argv, **given):
    """A child that the box can end later even when this process is gone: its id and the time that the system gave it are written down."""
    child = subprocess.Popen(argv, **given, **({} if WINDOWS else {"start_new_session": True}))
    who = [child.pid, boot(), made(child)]
    note = FOLDER / f"child-{child.pid}.json" if FOLDER else None
    STARTED[child.pid] = who, note
    if note:
        save(note, who)
    return child


def ended(child):
    _, note = STARTED.pop(child.pid, (None, None))
    if note:
        note.unlink(missing_ok=True)


def end_children(work):
    """Ends what the night's own commands left running, and says what of it still runs. A process that only has the same id was made at another time."""
    left = []
    for note in Path(work).glob("child-*.json"):
        who = load(note)
        if who:
            end_tree(who)
            end = time.monotonic() + 5
            while (still := runs(who, table())) and time.monotonic() < end:
                time.sleep(0.2)
            if still:
                left.append(who[0])
                continue
        note.unlink(missing_ok=True)
    if left:
        raise Refused(f"still running: {left}")


def fence(work, night):
    """Ends this process and its children as soon as the box is no longer this night's."""
    def watch():
        while True:
            time.sleep(0.5)
            with contextlib.suppress(OSError, ValueError):
                found = hold_of(work)
                if not found or found["night"] != night or found["state"] != "held":
                    for who, _ in list(STARTED.values()):
                        end_tree(who)
                    os._exit(3)

    threading.Thread(target=watch, daemon=True).start()


def run(argv, env=None, given="", timeout=600, cwd=None):
    """One command to its end. A command that is out of time is ended here, on the box, and has no exit code."""
    began = time.monotonic()
    made = {**os.environ, "PYTHONIOENCODING": "utf-8", **(env or {})}
    with spawn(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=made, cwd=cwd) as child:
        try:
            out, err = child.communicate(given.encode(), timeout)
            code = child.returncode
        except subprocess.TimeoutExpired:
            end_tree(STARTED[child.pid][0])
            child.kill()
            (out, err), code = child.communicate(), None
        ended(child)
    return {"exit": code, "out": out.decode(errors="replace"), "err": err.decode(errors="replace")[-4000:],
            "seconds": round(time.monotonic() - began, 3)}  # fmt: skip


def lock(path, label, night=None):
    """The box's lane lock: a folder, which only one caller can make. It is there with its label or not at all."""
    path = Path(path)
    new = path.with_name(f"{path.name}.{os.getpid()}.new")
    new.mkdir()
    (new / "label.txt").write_text(label)
    (new / "night.txt").write_text(night or "")
    try:
        if path.exists():  # only Windows refuses to rename over an empty folder
            raise FileExistsError
        os.rename(new, path)
    except OSError:
        shutil.rmtree(new)
        if not path.exists():
            raise
        return {"taken": True}
    return {"taken": False}


def text_of(path):
    try:
        return Path(path).read_text("utf-8").strip()
    except OSError:
        return None


def locked(path, label, night):
    """Whether the lane lock is this night's. One that names no night, or cannot be read, is somebody else's."""
    return bool(night) and text_of(Path(path) / "night.txt") == night and text_of(Path(path) / "label.txt") == label


def unlock(path, label, night=None):
    """Gives back the lock that this night took, and no other."""
    ours = locked(path, label, night)
    if ours:
        gone = Path(f"{path}.{os.getpid()}.old")
        os.rename(path, gone)
        shutil.rmtree(gone)
    return {"released": ours}


def taken(path):
    return {"taken": Path(path).exists(), "label": text_of(Path(path) / "label.txt")}


def look(paths):
    """What decides whether a night may start here. Reads only."""
    state, work = Path(paths["state"]), Path(paths["work"])
    programs = {name: sha(paths[name]) for name in ("engine", "probe")}
    return {"python": list(sys.version_info[:2]), **taken(paths["lock"]),
            "work": work.exists(), "above": work.parent.is_dir() and Path(paths["lock"]).parent.is_dir(), "programs": programs,
            "pack": sha(state / "model" / "manifest.json"), "running": len(running(paths)),
            "before": snapshot(**{name: paths[name] for name in ("state", "machine", "work")}, config=paths["settings"])}  # fmt: skip


def sha(path):
    try:
        with Path(path).open("rb") as handle:
            return hashlib.file_digest(handle, "sha256").hexdigest()
    except OSError:
        return None


def begin(work, night, label, paths, advisor, lease_s, night_s, tick_s, back_s, program):
    """Makes the night's folder, writes down what the box is now, and starts its guard. Nothing else is changed yet."""
    before = snapshot(paths["state"], paths["machine"], work, paths["settings"])
    os.mkdir(work, 0o700)
    now, record = time.time(), Path(work) / "hold.json"
    found = {
        "night": night, "label": label, "state": "held", "heard": now, "lease_s": lease_s, "ends": now + night_s, "tick_s": tick_s, "back_s": back_s,
        "paths": paths, "advisor": advisor, "before": before, "setup": False, "open": False, "made": [], "programs": [], "spent": 0.0}  # fmt: skip
    try:
        save(record, found)
        (Path(work) / "box.py").write_text(program, encoding="utf-8", newline="\n")
        arm(work)
    except (OSError, subprocess.SubprocessError) as error:  # without a guard there is no night
        why = f"no guard: {error} {getattr(error, 'stderr', '')}"[:600]
        try:
            disarm(work)
        except Refused as left:  # the task may run: it needs its program and this record, and then ends the night by itself
            save(record, {**found, "state": "returning", "why": why})
            raise Refused(f"{why}; {left}, so {work} stays for it") from None
        shutil.rmtree(work)
        raise Refused(why) from None
    return {"before": before}


def guard_argument(work):
    """What the scheduled task runs: the program in this night's own folder, which no other task has."""
    return f'"{Path(work) / "box.py"}" tick "{work}"'


def arm(work):
    """The guard: a scheduled task of this account, which runs each minute, with nobody signed in and after a restart too."""
    (Path(work) / "armed").write_text(GUARD)
    if WINDOWS:
        powershell(f"$a = New-ScheduledTaskAction -Execute '{sys.executable}' -Argument '{guard_argument(work)}'; "
                   "$t = (New-ScheduledTaskTrigger -Once -At (Get-Date) -RepetitionInterval (New-TimeSpan -Minutes 1)), (New-ScheduledTaskTrigger -AtStartup); "
                   "$p = New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType S4U -RunLevel Highest; "
                   "$s = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable "
                   "-MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Minutes 20); "
                   f"Register-ScheduledTask -TaskName '{GUARD}' -Action $a -Trigger $t -Principal $p -Settings $s | Out-Null; "
                   f"Start-ScheduledTask -TaskName '{GUARD}'")  # fmt: skip
    else:
        subprocess.Popen([sys.executable, str(Path(work) / "box.py"), "ticks", str(work)], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, start_new_session=True, cwd="/")  # fmt: skip


def disarm(work):
    """Takes this night's own guard away, and looks that it is gone. A task of the same name that runs something else is not touched."""
    if WINDOWS:
        own = f"Get-ScheduledTask | Where-Object {{ $_.TaskName -EQ '{GUARD}' -and $_.Actions.Arguments -EQ '{guard_argument(work)}' }}"
        for more in range(2, -1, -1):
            try:
                left = powershell(f"{own} | Unregister-ScheduledTask -Confirm:$false; {own} | ForEach-Object TaskName")
            except (OSError, subprocess.SubprocessError) as error:
                left = f"{error} {getattr(error, 'stderr', '')}"[:300]
            if not left:
                break
            if not more:
                raise Refused(f"the scheduled task {GUARD} may still be there: {left}")
            time.sleep(1)
    (Path(work) / "armed").unlink(missing_ok=True)


def tick(work):
    """One look of the guard. Says when it looked, so that the night can wait for a guard that really runs."""
    with contextlib.suppress(OSError):
        (Path(work) / "ticked").write_text(str(time.time()))
    found = hold_of(work)
    if not found or found["state"] in ("returned", "stuck"):
        return disarm(work)
    why = found.get("why") if found["state"] == "returning" else overdue(found)
    if why:
        bring_back(work, found["night"], why)
    return None


def ticks(work):
    """The scheduler of a box that has none of Windows'."""
    while (Path(work) / "armed").exists():
        with contextlib.suppress(Refused, OSError, ValueError, subprocess.SubprocessError):
            tick(work)
        time.sleep((hold_of(work) or {"tick_s": 60})["tick_s"])


def overdue(found):
    now = time.time()
    if now > found["ends"]:
        return "the night's time was up"
    # A clock that was set back by more than a minute says nothing about the time since then.
    if not -60 <= now - found["heard"] <= found["lease_s"]:
        return "the controlling host was not heard of any more"
    return None


def renew(work, night):
    with alone(work, 5):
        found = mine(work, night)
        if why := overdue(found):
            raise Refused(why)
        found["heard"] = time.time()
        save(Path(work) / "hold.json", found)
    return {"ticked": text_of(Path(work) / "ticked")}


def take(work, night):
    found = mine(work, night)
    return lock(found["paths"]["lock"], found["label"], night)


def give(work, night, stop, timeout):
    """Stops the pair and gives the lane lock back, in this order: a lock says that the box is free."""
    found, said = mine(work, night), {}
    if stop:
        said["status"] = run([*found["advisor"], "status"], timeout=timeout / 3)
        if said["status"]["exit"] != 3:  # 3: nothing is set up here
            to_be_ours(found)
            said["stop"] = run([*found["advisor"], "stop"], timeout=timeout / 2)
            if said["stop"]["exit"] != 0:
                raise Refused(f"the stage did not stop: {said['stop']['out'][-300:]}")
        if left := gone(found["paths"], ENDED_S):
            raise Refused(f"still running after the stop: {left}")
    return {**said, **unlock(found["paths"]["lock"], found["label"], night)}


def running(paths):
    """The ids of the night's programs that run. A stand-in's engine is another program than the one that is started."""
    return processes(paths.get("process", paths["engine"])) + processes(paths["probe"])


def gone(paths, wait_s):
    """Waits until none of the night's programs runs; the ids of those that still do."""
    end = time.monotonic() + wait_s
    while (left := running(paths)) and time.monotonic() < end:
        time.sleep(0.2)
    return left


def registered(paths):
    """The service of the pair on this box, asked of the service manager: the id of the setup that made it, "" when it has none,
    and what proves its process. None when there is no service.
    """
    seen = table()  # read first: a process that got the service's id afterwards is not taken for it
    if WINDOWS:
        said = powershell(f"$s = Get-CimInstance Win32_Service -Filter \"Name='{SERVICE}'\"; if ($s) {{ \"$($s.ProcessId) $($s.DisplayName)\" }}")
        if not said:
            return None
        pid, _, name = said.partition(" ")
        made_by = re.search("(?:^| )([0-9a-f]{32})$", name)
        return {"setup": made_by[1] if made_by else "", "process": [int(pid), boot(), seen[int(pid)]["made"]] if int(pid) in seen else None}
    return load(Path(paths["machine"]).parent / "service.json")  # the stand-in's own service manager


def setups(paths):
    """The ids of the setups that this box has: the registered service's and that of the profile's record."""
    service, recorded = registered(paths), (load(Path(paths["state"]) / "state.json") or {}).get("setup_id")
    return ({service["setup"]} if service else set()) | ({recorded} if recorded else set())


def whose(found):
    """Whether what is set up here is this night's: `ours`, `another's`, or `unknown`.

    Each setup has an id. The night writes down the ids of its own when a setup command has ended. One that was cut off left none:
    what is there is then the night's as long as its lane lock is, for no other lane sets up a box under it.
    """
    paths = found["paths"]
    if setups(paths) <= set(found["made"]):
        return "ours"
    if not found["open"]:
        return "another's"
    return "ours" if locked(paths["lock"], found["label"], found["night"]) else "unknown"


def to_be_ours(found):
    if (who := whose(found)) != "ours":
        raise Refused(f"the setup on this box is {who}")


def set_up(work, night, argv, timeout):
    """The product's setup. That it began is written down first: from then on the way back has a removal in it."""
    record = Path(work) / "hold.json"
    with alone(work):
        found = mine(work, night)
        to_be_ours(found)
        save(record, {**found, "setup": True, "open": True})
    said = run(argv, timeout=timeout)
    with alone(work):
        found = mine(work, night)
        save(record, {**found, "open": False, "made": sorted({*found["made"], *setups(found["paths"])})})
    return said


def advise(work, night, argv, timeout):
    """A command of the product that changes the pair: only for the night's own."""
    to_be_ours(mine(work, night))
    return run(argv, timeout=timeout)


def own_programs(paths):
    """What proves each running program of the pair that the registered service began."""
    service, seen = registered(paths), table()
    pids = family(service["process"], seen) if service and service["process"] else []
    return [[pid, boot(), seen[pid]["made"]] for pid in pids if pid in running(paths)]


def end_programs(found, wait_s):
    """Waits for the night's own programs, and then ends them. Those of others, by the same path, go on."""
    def left():
        seen = table()
        return [who for who in found["programs"] if runs(who, seen)]

    for last in (False, True):
        end = time.monotonic() + wait_s
        while left() and time.monotonic() < end:
            time.sleep(0.2)
        for who in left():
            if last:
                raise Refused(f"still running: {who[0]}")
            end_tree(who)


def bring_back(work, night, why):
    """The box as it was: what the controlling host calls at the end, and what the guard calls when there is none.

    Each step looks at what is there, so that an attempt that was cut off, also by a restart, is simply made again. Only what is
    proved to be the night's is ended or removed. A box that still has something of the pair keeps its lane lock; what is proved
    to be somebody else's does not hold it, and is named.
    """
    if not (Path(work) / "hold.json").exists():
        raise Refused("no night has this box")
    with alone(work, 1):
        found, record = mine(work, night, ("held", "returning", "returned", "stuck")), Path(work) / "hold.json"
        if found["state"] == "returned":
            disarm(work)
            return found["outcome"]
        now_s, last_s = time.time(), found["back_s"] / 8  # what an attempt needs even when each command is cut off at once
        if found["state"] == "stuck":  # a person asks again
            found["spent"] = 0.0
        elif "tried" in found:  # the wait since the last attempt counts too, but not the time that the box was off
            found["spent"] += min(max(0, now_s - found["tried"]), 2 * found["tick_s"])
        found.update(state="returning", why=found.get("why") or why, tried=now_s)
        save(record, found)
        started, paths, before = time.monotonic(), found["paths"], found["before"]
        said, others = {"why": found["why"], "began": time.time()}, set()

        def left(most):
            return max(5, min(most, found["back_s"] - last_s - found["spent"] - (time.monotonic() - started)))

        def now():
            return snapshot(paths["state"], paths["machine"], work, paths["settings"])

        try:
            time.sleep(1)  # the fence of each command that still runs looks twice in this time
            end_children(work)
            said["setup"] = whose(found)
            if found["setup"] and said["setup"] == "ours":
                found["programs"] += [who for who in own_programs(paths) if who not in found["programs"]]
                save(record, found)  # once the service is gone nothing else proves them
                if any(now()[name] != before[name] for name in CHANGED):
                    said["stop"] = run([*found["advisor"], "stop"], timeout=left(120))
                    said["remove"] = run([*found["advisor"], "remove"], timeout=left(180))
            elif said["setup"] == "another's":
                others |= set(CHANGED)
            end_programs(found, ENDED_S)
            others |= {"settings"} if restore(paths["settings"], work)["foreign"] else set()
            after, said["strangers"] = now(), running(paths)
            said["after"] = after
            said["left"] = [name for name in (*CHANGED, "settings") if after[name] != before[name]]
            if said["strangers"]:
                said["left"].append("programs")
                # Under the night's lock nobody else starts one: then it may be the night's, without a proof.
                if not locked(paths["lock"], found["label"], night):
                    others.add("programs")
                    others |= {"system"} if {**after["system"], "programs": 0} == {**before["system"], "programs": 0} else set()
            if set(said["left"]) <= others:
                said["unlocked"] = unlock(paths["lock"], found["label"], night)["released"]
                found["state"] = "returned"
        except (Refused, OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
            said["left"], said["failed"] = ["unknown"], f"{type(error).__name__} {error}"
        found["spent"] += time.monotonic() - started
        found.update(outcome=said, tried=time.time())
        if found["state"] != "returned" and found["spent"] >= found["back_s"] - last_s:
            found["state"] = "stuck"
        said["state"], said["others"] = found["state"], sorted(others)
        save(record, found)
        if found["state"] == "returned":
            disarm(work)
        return said


def outcome(work, night):
    """What became of the box, as far as it is. Reads only."""
    found = mine(work, night, ("held", "returning", "returned", "stuck"))
    return {**found.get("outcome", {}), "state": found["state"]}


def key(work, name):
    """A key for the link probe alone, in the night's own folder."""
    path = Path(work) / name
    if not path.exists():
        subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", name, "-f", str(path)], stdin=subprocess.DEVNULL, check=True)
    return {"public": path.with_name(name + ".pub").read_text()}


def write(path, text):
    Path(path).write_text(text, encoding="utf-8", newline="\n")
    return {}


def serve(argv, until, timeout):
    """Runs a command until the file `until` is there. Its first line is passed on: it says that it is ready."""
    child = spawn(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(json.dumps({"ready": child.stdout.readline()}), flush=True)
    end = time.monotonic() + timeout
    while child.poll() is None and not Path(until).exists() and time.monotonic() < end:
        time.sleep(0.2)
    early = child.poll()
    child.kill()
    rest = child.communicate()[0]
    ended(child)
    return {"ended_early": early, "rest": rest}


def interface(address, peer):
    """The adapter that has the address: its name, its rate, what it is made of and the bytes that went through it, and the
    name of the adapter that the way to the peer goes over.
    """
    if not WINDOWS:
        raise SystemExit("interface: only on Windows; a stand-in brings its own")
    text = powershell(f"$a = Get-NetIPAddress -IPAddress '{address}' | Get-NetAdapter; $s = $a | Get-NetAdapterStatistics; "
                      f"$r = @(Find-NetRoute -RemoteIPAddress '{peer}' | Where-Object InterfaceAlias | ForEach-Object InterfaceAlias | Select-Object -Unique) -join ','; "
                      "@{Name=$a.Name; bps=[int64]$a.TransmitLinkSpeed; medium=\"$($a.PhysicalMediaType)\"; sent=[int64]$s.SentBytes; "
                      "received=[int64]$s.ReceivedBytes; route=$r} | ConvertTo-Json -Compress")  # fmt: skip
    return json.loads(text)


def wait_status(status, timeout, code, text):
    """Asks the product until its status ends with `code` and says `text`, every second. When the time is up, its last whole
    answer counts, not the one that was cut off.
    """
    began, whole = time.monotonic(), None
    end = began + timeout
    while True:
        said = run(status, timeout=max(1, end - time.monotonic()))
        if said["exit"] is None and whole:
            said = whole
        if (said["exit"] == code and text in said["out"]) or time.monotonic() >= end:
            break
        whole = said
        time.sleep(1)
    return {**said, "waited": round(time.monotonic() - began, 3)}


def ask(url, body, timeout):
    """One question to the front half. That it was sent is said at once: only then can it be cut in the middle."""
    where, began = urlsplit(url), time.monotonic()
    connection = http.client.HTTPConnection(where.hostname, where.port, timeout=timeout)
    try:
        connection.request("POST", where.path, json.dumps(body).encode(), {"Content-Type": "application/json"})
        print(json.dumps({"sent": True}), flush=True)
        reply = connection.getresponse()
        status, text = reply.status, reply.read().decode()
    except (OSError, http.client.HTTPException) as error:
        status, text = None, str(error)
    finally:
        connection.close()
    return {"status": status, "body": text, "seconds": round(time.monotonic() - began, 3)}


def processes(program):
    """The ids of the running copies of exactly this program."""
    wanted = os.path.normcase(program) if WINDOWS else os.path.realpath(program)
    return [pid for pid, row in table().items() if row["program"] == wanted]


def lose(work, night, program):
    """Ends the engine at once, without a goodbye to the other half, and looks that it is gone. Only the one that this night's
    own service runs: another copy is somebody else's, and then nothing is ended.
    """
    found, pids = mine(work, night), processes(program)
    own = [who for who in own_programs(found["paths"]) if who[0] in pids] if whose(found) == "ours" else []
    if len(pids) != 1 or len(own) != 1:
        return {"killed": 0, "found": len(pids), "own": len(own), "pid": None, "gone": False}
    if WINDOWS:
        killed = int(subprocess.run(["taskkill", "/F", "/PID", str(pids[0])], stdin=subprocess.DEVNULL, capture_output=True, check=False).returncode == 0)
    else:
        os.kill(pids[0], 9)
        killed = 1
    end = time.monotonic() + 10
    while (left := pids[0] in processes(program)) and time.monotonic() < end:
        time.sleep(0.1)
    return {"killed": killed, "found": 1, "own": 1, "pid": pids[0], "gone": not left}


def answer(argv, env, log, jobs, reference, memory, limit, step, timeout):
    """Drives stage 0 over stdin and stdout: the two whole answers, this box's memory while it holds both, and then the
    reference answer again from every place where the pick was another one at a gap that the rule allows.
    """
    log = Path(log)
    end = time.monotonic() + timeout
    with log.open("wb") as errors:
        child = spawn(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errors, env={**os.environ, **env})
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
        ended(child)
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


def hook(argv, state, work):
    """The session's hook after the third failed run of one test: where a session asks the advisor by itself."""
    home = Path(work) / f"session-{time.time_ns()}"
    home.mkdir(parents=True)
    lines = [message("make the parser handle empty input")]
    for n in range(3):
        lines += [call(n), failed(n)] + ([patch()] if n < 2 else [])
    rollout = home / "rollout.jsonl"
    rollout.write_text("\n".join(json.dumps({"type": "response_item", "payload": line}) for line in lines), encoding="utf-8")
    given = {"session_id": home.name, "transcript_path": str(rollout), "cwd": str(home), "stop_hook_active": False, "tool_use_id": "c2"}
    variables = {"HOME": str(home), "RAGON_ADVISOR_STATE_DIR": state, **session_variables(state)}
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
        try:
            name, size = path.relative_to(root), path.stat().st_size
        except FileNotFoundError:  # it went while we looked
            continue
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
            f"guard=@(Get-ScheduledTask | Where-Object TaskName -EQ '{GUARD}').Count;"
            f"programs=@(Get-CimInstance Win32_Process -Filter \"Name='{PROGRAM}'\").Count}} | ConvertTo-Json -Compress"))  # fmt: skip
    else:
        system = {**json.loads((Path(machine).parent / "system.json").read_text()), "guard": int((Path(work) / "armed").exists())}
    guard = system.pop("guard")
    # Settings can hold secrets: only their digest leaves the box.
    settings = hashlib.sha256(Path(config).read_bytes()).hexdigest() if Path(config).exists() else None
    return {"state": names(state), "machine": names(machine), "work": names(work), "settings": settings, "system": system, "guard": guard}


def stage(machine):
    """What setup recorded for the service: the engine's digest and the pack's. The key beside it is not read."""
    found = json.loads((Path(machine) / "link" / "stage.json").read_text("utf-8"))
    return {**{name: found[name] for name in ("engine", "build", "manifest", "split")}, "now": sha(found["engine"])}


def bytes_of(path):
    return path.read_bytes() if path.exists() else None


def text64(value):
    return None if value is None else base64.b64encode(value).decode()


def untouched(path, kept):
    """Whether the settings are what the night last wrote, or found. A write of its own that was cut off by a restart left the
    beginning of its text; without such a write the same bytes are somebody else's.
    """
    now, cut = bytes_of(path), kept["writing"]
    return text64(now) == kept["now"] or (cut is not None and now is not None and base64.b64decode(cut).startswith(now))


def put(path, record, kept, value):
    """Writes the settings. What is about to be written is kept first, and that it is written afterwards."""
    save(record, {**kept, "writing": text64(value)})
    with path.open("wb") as out:
        out.write(value)
        out.flush()
        os.fsync(out.fileno())
    kept.update(now=text64(value), writing=None)
    save(record, kept)


def turn(settings, work, on):
    """Sets the preview's switch, which is off by itself. What was there is kept in the night's folder first. Settings that somebody
    else has changed since then are left alone, and the switch is not set.
    """
    path, record = Path(settings), Path(work) / "settings.json"
    kept = load(record)
    if kept is None:
        was = text64(bytes_of(path))
        kept = {"was": was, "made": [str(folder) for folder in path.parents if not folder.exists()], "now": was, "writing": None}
    lines = [line for line in base64.b64decode(kept["was"] or "").decode("utf-8").splitlines() if not line.strip().startswith(SWITCH)]
    at = next((n + 1 for n, line in enumerate(lines) if line.strip() == "[features]"), None)
    if at is None:
        lines.append("[features]")
        at = len(lines)
    lines.insert(at, f"{SWITCH} = {str(on).lower()}")
    text = "\n".join(lines) + "\n"
    if tomllib.loads(text)["features"][SWITCH] is not on:
        raise Refused("the switch cannot be set in these settings")
    if not untouched(path, kept):
        return {"refused": "somebody else has changed the settings since the night began"}
    save(record, kept)
    path.parent.mkdir(parents=True, exist_ok=True)
    put(path, record, kept, text.encode())
    return {}


def restore(settings, work):
    """The settings as they were, byte for byte; a file or a folder that was not there goes again. Settings that somebody else
    has changed since then are left alone, and said.
    """
    path, record = Path(settings), Path(work) / "settings.json"
    kept = load(record)
    if kept is None:
        return {"kept": False, "foreign": False}
    if text64(bytes_of(path)) != kept["was"]:
        if not untouched(path, kept):
            return {"kept": True, "foreign": True}
        if kept["was"] is None:
            path.unlink()
        else:
            put(path, record, kept, base64.b64decode(kept["was"]))
    for folder in kept["made"]:  # the innermost first
        with contextlib.suppress(OSError):  # not empty: somebody else uses it by now
            os.rmdir(folder)
    return {"kept": True, "foreign": False}


def clean(work, night=None):
    """Deletes the night's folder, once the box is back. A folder without the night's record is somebody else's."""
    folder = Path(work)
    found = hold_of(folder) if folder.is_dir() else None
    if found:
        mine(folder, night, ("returned",))
        disarm(folder)  # a task whose program is gone would stay for ever
        for more in range(20, -1, -1):  # Windows: until the guard's last look has ended
            shutil.rmtree(folder, ignore_errors=bool(more))
            if not folder.exists():
                break
            time.sleep(0.5)
    return {"work": names(folder), "there": folder.exists()}


# What may run without a night, what reads or ends a night in any state, and what only runs while the night has the box.
FREE = {f.__name__: f for f in (taken, look, begin)}
ENDING = {f.__name__: f for f in (bring_back, outcome, clean)}
HELD = {f.__name__: f for f in (run, renew, take, give, set_up, advise, key, write, serve, interface, wait_status, ask, lose, answer, hook, stage, snapshot, turn)}


def main(request):
    global FOLDER  # noqa: PLW0603 - one request, one process
    action, given, night, work = (request[name] for name in ("action", "with", "night", "work"))
    if action in ENDING or action in ("renew", "take", "give", "set_up", "advise", "lose"):
        given = {"work": work, "night": night, **given}
    try:
        if action in HELD:
            mine(work, night)
            FOLDER = Path(work)
            fence(work, night)
        # What a way back would undo is never done beside one.
        with alone(work) if action in ("take", "turn") else contextlib.nullcontext():
            if action in ("take", "turn"):
                mine(work, night)
            said = {**FREE, **ENDING, **HELD}[action](**given)
    except Refused as error:
        said = {"refused": str(error)}
    print(json.dumps({"night": night, "said": said}), flush=True)


if __name__ == "__main__" and len(sys.argv) == 3:
    {"tick": tick, "ticks": ticks}[sys.argv[1]](sys.argv[2])
