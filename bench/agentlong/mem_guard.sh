#!/bin/bash
# mem_guard.sh pid:PID|container:NAME LOG: kills a model server before the host's memory runs out; the rule and its
# reasons are in mem_guard.py (one implementation for Linux and Windows).
exec python3 "$(dirname "$(readlink -f "$0")")/mem_guard.py" "$@"
