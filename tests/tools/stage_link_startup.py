"""Query the production stage command from inside its first loader call, before it opens the weights."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import ports

FIXTURES = Path(__file__).resolve().parents[1] / "flash_next"


def check(stage, client, keygen, root):
    keys = [root / f"key{i}" for i in range(3)]
    for key in keys:
        subprocess.run([keygen, "-q", "-t", "ed25519", "-N", "", "-C", "fixture", "-f", key], check=True, timeout=5)
    # The small checkpoint: a stage reads its row's width from the files' headers before the loader.
    subprocess.run([stage, "--make", root, FIXTURES, "1,2,3"], check=True, timeout=30)

    record = root / "installed"
    for index in (1, 2):
        for configured in (False, True):
            port = ports.free()
            with ports.held("localhost") as downstream:
                argv = [stage, "--pause-at-load", "--stage", str(index), "--listen", f"localhost:{port}",
                        "--ckpt", root, "--link-key", keys[index], "--link-peers", keys[index - 1].with_suffix(".pub")]
                if index == 1:
                    argv += ["--peer", f"localhost:{downstream}", "--next-link-peers", keys[2].with_suffix(".pub")]
                if configured:
                    argv += ["--record", record]
                env = dict(os.environ, RAGON_ADVISOR_MAC_CHAIN="1")
                with subprocess.Popen(argv, stdin=subprocess.PIPE, stderr=subprocess.PIPE, env=env) as proc:
                    try:
                        for line in proc.stderr:
                            if line.rstrip() == b"fixture entered loader":
                                break
                        else:
                            raise AssertionError(f"stage {index} did not reach its loader (record={configured})")

                        def ask(request, caller, expected=b""):
                            done = subprocess.run(
                                [client, request, str(port), keys[caller], keys[index].with_suffix(".pub")],
                                input=expected, capture_output=True, timeout=8,
                            )
                            if done.returncode:
                                raise AssertionError(f"stage {index}, caller {caller}, {request}: {done.stderr.decode()}")

                        for caller in ((0, 2) if index == 1 else (1,)):
                            ask("--loading-probe", caller)
                            ask("--loading-record", caller, b"not ready\n")
                        if configured:
                            for text in (b'{"half":1}\n{"half":2}\n', b"replacement without LF"):
                                pending = root / "pending"
                                pending.write_bytes(text)
                                os.replace(pending, record)
                                ask("--loading-record", index - 1, text)
                            record.unlink()
                            ask("--loading-record", index - 1, b"not ready\n")
                    finally:
                        proc.communicate(input=b"finish\n", timeout=5)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        check(*sys.argv[1:], Path(folder))
