#!/usr/bin/env python3
"""A Mac text server gives back the memory of large requests, on the real Metal server with a generated model
(tests/server/tiny_recall.py). By default macOS keeps charging the server for what it freed: 1,042 MiB after the first
answer, 4,273 MiB five minutes after bodies of up to 64 MiB. The server starts itself again with the setting that changes
this (src/serve/host_memory.cpp, mac_returns_freed_blocks), so what that second start must keep is tested too.

    python3 tests/metal_freed_memory_test.py SERVER      (ctest: metal_freed_memory; macOS only)
"""
import ctypes
import http.client
import json
import os
import select
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "server"))
sys.dont_write_bytecode = True

import tiny_recall as tiny  # noqa: E402

MIB, CONTEXT = 1 << 20, 4096
ALLOWED = 256 * MIB  # above the level after the first answer; the kept blocks of this series are over 1 GiB
SETTING = "MallocLargeCache"
RECORDS = [("A", "B"), ("B", "C"), ("C", "D"), ("D", ".")]
SERVER = Path(sys.argv[1]).resolve()
LIBC = ctypes.CDLL(None, use_errno=True)


def charged(pid):
    """What macOS charges the process for, in bytes: ri_phys_footprint of rusage_info_v4."""
    info = (ctypes.c_uint64 * 64)()
    assert LIBC.proc_pid_rusage(pid, 4, info) == 0, f"no reading of process {pid}"
    return info[2 + 7]  # after the 16 bytes of the uuid: user, system, idle and interrupt wakeups, pageins, wired, resident


def started_with(pid):
    """The arguments and the environment the process was last started with (KERN_PROCARGS2)."""
    name, size = (ctypes.c_int * 3)(1, 49, pid), ctypes.c_size_t(1 << 20)
    raw = ctypes.create_string_buffer(size.value)
    assert LIBC.sysctl(name, 3, raw, ctypes.byref(size), None, 0) == 0, os.strerror(ctypes.get_errno())
    count = int.from_bytes(raw.raw[:4], sys.byteorder)
    words = raw.raw[4:size.value].split(b"\0", 1)[1].lstrip(b"\0").split(b"\0")
    rest = words[count:]
    return [os.fsdecode(w) for w in words[:count]], [os.fsdecode(w) for w in rest[:rest.index(b"")]]


def arguments(model, port, *more):
    return ["--model", str(model), "--port", str(port), "--sessions", "1", "--max-context", str(CONTEXT),
            "--host-reserve-mb", "0", "--admit-reserve-mb", "0", *more]


def environment(**more):
    kept = {k: v for k, v in os.environ.items() if not k.startswith(("RAGON_", "Malloc"))}
    return {**kept, "RAGON_METAL_PROJ": "fp8", **more}


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_ready(log, running):
    end = time.monotonic() + 60
    while "listening on" not in log.read_text():
        assert running() and time.monotonic() < end, "no server: " + log.read_text()[-2000:]
        time.sleep(0.05)


@contextmanager
def serve(root, *more, model=None, env=None, **popen):
    port, log = free_port(), root / "serve.log"
    with open(log, "w") as out:
        proc = subprocess.Popen([SERVER, *arguments(model or root, port, *more)], stdout=out, stderr=out,
                                env=env or environment(), **popen)
    try:
        wait_ready(log, lambda: proc.poll() is None)
        yield proc, port, log
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait()


def complete(port, size=0, key=None):
    """One answer to a body of `size` bytes: text in the field `stop`, which the model's context does not limit."""
    body = json.dumps({"prompt": tiny.prompt(RECORDS, 128, 0), "temperature": 0, "max_tokens": 3, "stop": "#"})
    body = body.replace('"#"', '"' + "example text " * (max(0, size - len(body)) // 13) + '#"').encode()
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=100)
    c.request("POST", "/v1/completions", body, {"Content-Type": "application/json",
                                                **({"Authorization": f"Bearer {key}"} if key else {})})
    reply = c.getresponse()
    status, text = reply.status, reply.read()
    c.close()
    assert status == 200, f"{status}: {text[:300]}"
    answer = json.loads(text)["choices"][0]["text"]
    assert answer == tiny.walk(RECORDS, 3), answer


def same_environment(got, want):
    """`got`: the lines of a started process; `want`: the variables it should have. macOS adds its own __CF ones."""
    lines = [f"{k}={v}" for k, v in want.items()]
    names = {v.split("=", 1)[0] for v in {*got, *lines} if got.count(v) != lines.count(v) and not v.startswith("__CF")}
    assert not names, f"the environment differs in {', '.join(sorted(names))}"


def the_environment_check_names_variables_only(_root):
    """Its message goes to a log, and the values are those of whoever runs the test."""
    want = {"SAME": "v-same", "CHANGED": "v-old", "MISSING": "v-missing"}
    same_environment(["__CF_X=v-cf", "SAME=v-same", "CHANGED=v-old", "MISSING=v-missing"], want)
    for got, names in ((["SAME=v-same", "CHANGED=v-new", "ADDED=v-added"], ["ADDED", "CHANGED", "MISSING"]),
                       (["SAME=v-same", "SAME=v-same", "CHANGED=v-old", "MISSING=v-missing"], ["SAME"])):
        try:
            same_environment(got, want)
        except AssertionError as e:
            message = str(e)
        else:
            raise AssertionError(f"no difference seen in {names}")
        assert "v-" not in message, "the message shows a value"
        assert all(n in message for n in names), message


def gives_back_the_memory_of_large_requests(root):
    with serve(root) as (proc, port, _):
        complete(port)
        warm = charged(proc.pid)
        for step in range(1, 17):
            complete(port, step * 4 * MIB - 64)
        end = time.monotonic() + 10
        while (after := charged(proc.pid)) > warm + ALLOWED and time.monotonic() < end:
            time.sleep(0.5)
        print(f"charged: {warm / MIB:.0f} MiB after the first answer, {after / MIB:.0f} MiB after bodies of 4 to 64 MiB")
        assert after <= warm + ALLOWED, f"{(after - warm) / MIB:.0f} MiB of freed memory still charged"


def the_second_start_keeps_what_the_first_was_given(root):
    """Arguments, environment, working folder, process id, descriptors, ignored signals and the log."""
    read, write = os.pipe()
    env = environment(RAGON_API_KEY="a key", OTHER="two words = ü")
    name = "tiny ü 'quoted' model"
    with serve(root, "--served-model-name", name, model=".", env=env, cwd=root, pass_fds=[write],
               preexec_fn=lambda: signal.signal(signal.SIGHUP, signal.SIG_IGN)) as (proc, port, log):
        os.close(write)
        complete(port, key="a key")  # the process started here is the one that answers
        argv, got = started_with(proc.pid)
        assert argv == [str(SERVER), *arguments(".", port, "--served-model-name", name)], argv
        same_environment(got, {**env, SETTING: "0"})
        assert log.read_text().count("listening on") == 1, log.read_text()
        os.kill(proc.pid, signal.SIGHUP)
        time.sleep(0.2)
        assert proc.poll() is None, "a signal ignored at the start ended the server"
        assert not select.select([read], [], [], 0)[0], "the descriptor it was given is closed"
    assert select.select([read], [], [], 5)[0], "the descriptor outlived the server"
    os.close(read)


def a_stop_signal_still_saves(root):
    with serve(root, "--reopen", str(root / "kept")) as (proc, port, log):
        complete(port)
        proc.terminate()
        assert proc.wait(30) == 0, log.read_text()[-2000:]
        assert "saving the kept conversations" in log.read_text(), log.read_text()[-2000:]


def start_changed(words, env, log, change):
    """The process id of a program started with its output in `log`, to which `change` is made after it was started and before it
    runs: it cannot start itself again."""
    argv = (ctypes.c_char_p * (len(words) + 1))(*map(os.fsencode, words), None)
    given = [os.fsencode(f"{k}={v}") for k, v in env.items()]
    envp = (ctypes.c_char_p * (len(given) + 1))(*given, None)
    actions, attributes, pid = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_int()
    with open(log, "w") as out:
        LIBC.posix_spawn_file_actions_init(ctypes.byref(actions))
        for fd in (1, 2):
            LIBC.posix_spawn_file_actions_adddup2(ctypes.byref(actions), out.fileno(), fd)
        LIBC.posix_spawnattr_init(ctypes.byref(attributes))
        LIBC.posix_spawnattr_setflags(ctypes.byref(attributes), ctypes.c_short(0x80))  # POSIX_SPAWN_START_SUSPENDED
        error = LIBC.posix_spawn(ctypes.byref(pid), words[0].encode(), ctypes.byref(actions), ctypes.byref(attributes), argv, envp)
    assert error == 0, os.strerror(error)
    change()
    os.kill(pid.value, signal.SIGCONT)
    return pid.value


def serves_without_a_second_start(root, change):
    """`change` is made to the program's file after the program was started and before it runs: it cannot start itself
    again, says so in its log and serves as the version it is."""
    program, log, port = root / "once", root / "once.log", free_port()
    shutil.copy2(SERVER, program)
    pid = start_changed([str(program), *arguments(root, port)], environment(), log, lambda: change(program))
    ended = []

    def running():
        if not ended and os.waitpid(pid, os.WNOHANG)[0]:
            ended.append(True)
        return not ended
    try:
        wait_ready(log, running)
        complete(port)
        assert "macOS may keep charging this server" in log.read_text(), log.read_text()
        assert f"{SETTING}=0" not in started_with(pid)[1], "it was started again"
    finally:
        if running():
            os.kill(pid, signal.SIGKILL)
            os.waitpid(pid, 0)
        program.unlink()


def a_file_that_may_not_run_is_not_started(root):
    serves_without_a_second_start(root, lambda program: program.chmod(0o644))


def another_version_is_not_started(root):
    """An update puts another file at the program's path."""
    def update(program):
        new = root / "update"
        new.write_text("#!/bin/sh\necho another version was started\n")
        new.chmod(0o755)
        new.replace(program)
    serves_without_a_second_start(root, update)


def main():
    failed = 0
    with tempfile.TemporaryDirectory() as folder:
        root = tiny.write_metal_models(Path(folder).resolve(), CONTEXT, tag=(ord("~"),))
        for test in (the_environment_check_names_variables_only, gives_back_the_memory_of_large_requests,
                     the_second_start_keeps_what_the_first_was_given, a_stop_signal_still_saves,
                     a_file_that_may_not_run_is_not_started, another_version_is_not_started):
            start = time.monotonic()
            try:
                test(root)
                verdict = "ok"
            except (AssertionError, OSError, subprocess.TimeoutExpired) as e:
                failed += 1
                verdict = f"FAIL {e}"
            print(f"{test.__name__}: {verdict} ({time.monotonic() - start:.1f} s)", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
