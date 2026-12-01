#!/bin/bash
# The serving gate (docs/serving-gate.md): gate.sh --platform gb10 --build DIR [--previous RUNDIR] --out RUNDIR
exec python3 "$(dirname "$(readlink -f "$0")")/gate.py" "$@"
