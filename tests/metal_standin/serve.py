#!/usr/bin/env python3
"""Starts the stand-in Metal server (METAL_STANDIN_BIN) with the arguments the CUDA server's tests pass, without the flags
only that server has, so those tests run unchanged on the Metal server's source."""
import os
import sys

CUDA_ONLY = {"--no-kv-pages": 1, "--batch": 2, "--prefix-kv-mb": 2, "--vision": 2}  # words each takes
args, given = [], sys.argv[1:]
while given:
    words = CUDA_ONLY.get(given[0])
    if words is None:
        args.append(given[0])
    given = given[words or 1:]
server = os.environ["METAL_STANDIN_BIN"]
os.environ["RAGON_METAL_SERVE_HOST_LOOP"] = "1"  # the stand-in has no GPU pick loop
os.execv(server, [server, *args, "--host-reserve-mb", "0", "--admit-reserve-mb", "0"])
