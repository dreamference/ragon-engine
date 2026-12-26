"""Measure a draft-sized TCP exchange on the configured stage link before loading."""
import json
import select
import shlex
import socket
import statistics
import subprocess
import sys
import time
from pathlib import Path

SIZES = (1, 4 * 32768)
SAMPLES = 51


def receive(sock, size):
    while size:
        part = sock.recv(size)
        if not part:
            raise ConnectionError("short link record")
        size -= len(part)


def peer(mode, address, port):
    if mode == "receive":
        with socket.create_server((address, port)) as server:
            server.settimeout(20)
            print(f"ready {server.getsockname()[1]}", flush=True)
            conn, _ = server.accept()
            with conn:
                conn.settimeout(10)
                conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                for _ in range(SAMPLES):
                    for size in SIZES:
                        receive(conn, size)
                        conn.sendall(bytes(112))
    else:
        values = {size: [] for size in SIZES}
        with socket.create_connection((address, port), timeout=10) as conn:
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            for i in range(SAMPLES):
                for size in SIZES:
                    payload = bytes(size)
                    start = time.perf_counter_ns()
                    conn.sendall(payload)
                    receive(conn, 112)
                    values[size].append((time.perf_counter_ns() - start) / 1e6)
        small, drafted = (statistics.median(values[s][1:]) for s in SIZES)
        print(json.dumps({"samples_ms": values, "small_exchange_ms": small,
                          "draft_exchange_ms": drafted, "one_way_estimate_ms": drafted - small / 2}))


def measure(config):
    from spark import SSH
    address = config["address"].rsplit(":", 1)[0]
    boxes = config["boxes"]
    def cmd(stage, *args):
        return ["ssh", *SSH, boxes[stage]["ssh"], shlex.join(args)]
    # Confirm the host route on both ends. The clock for every timed exchange is on the sender.
    other = address
    links = []
    for stage in range(2):
        route = json.loads(subprocess.check_output(cmd(stage, "ip", "-j", "route", "get", other), timeout=20))[0]
        dev = route["dev"]
        speed = int(subprocess.check_output(cmd(stage, "cat", f"/sys/class/net/{dev}/speed"), timeout=20))
        duplex = subprocess.check_output(cmd(stage, "cat", f"/sys/class/net/{dev}/duplex"), timeout=20).strip()
        if speed != 2500 or duplex.lower() != b"full":
            raise ValueError(f"stage {stage}: expected full-duplex 2500 Mbit/s")
        links.append(dict(stage=stage, interface=dev, mbit_s=speed))
        other = route["prefsrc"]
    def request(stage, mode):
        program = str(Path(boxes[stage]["folder"]) / "crossing.py")
        return cmd(stage, "timeout", "60", "python3", program, mode, address, "18399")
    with subprocess.Popen(request(1, "receive"), stdout=subprocess.PIPE) as receiver:
        try:
            if not select.select([receiver.stdout], [], [], 25)[0] or receiver.stdout.readline().strip() != b"ready 18399":
                raise RuntimeError("link receiver did not start")
            proof = json.loads(subprocess.check_output(request(0, "send"), timeout=60))
            if receiver.wait(timeout=10):
                raise RuntimeError("incomplete exchange")
        finally:
            if receiver.poll() is None:
                receiver.terminate()
    return dict(links=links, **proof)


if __name__ == "__main__":
    peer(sys.argv[1], sys.argv[2], int(sys.argv[3]))
