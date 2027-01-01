#!/usr/bin/env bash
# est_minutes=4
# runs/5453_pair.sh ONE TWO ONE_ADDR TWO_ADDR DIR: what the stage link carries between two machines joined by a direct
# cable, by RDMA against TLS over the same cable: five alternating pairs each way. ONE and TWO are ssh names; the addresses
# are those of the cable's ports (fe80::1%IFACE will do); DIR on both holds ragon-link-cable-bench, built from this commit
# with infiniband/verbs.h. No root, no GPU, no model. Ports 7453 and 7454 of the cable's addresses must be free.
# It fails when a check breaks, when a cable check moved rows over TLS, or when a TLS check did not. How much faster the
# cable is, the table says: it sets no bar.
set -u
[[ $# == 5 ]] || { sed -n '3,9p' "$0"; exit 64; }
box=("$1" "$2") addr=("$3" "$4") dir=$5
cd "$(dirname "$0")/.." || exit 1
head=$(git rev-parse HEAD)
tmp=$(mktemp -d)
far='' pid=''
stop() {
    [[ -n $pid ]] || return 0
    # The far end prints its own processor time when it is told to stop.
    ssh "$far" "kill $pid; timeout 20 tail --pid=$pid -f /dev/null; tail -n 1 '$dir/5453.far'"
    pid=''
}
trap 'stop >/dev/null; rm -rf "$tmp"; for b in "${box[@]}"; do ssh "$b" "rm -f $dir/5453.*"; done' EXIT

check() {  # NEAR FAR tls|cable: one JSON line
    local near=$1 f=$2 way=$3 near_cable='' far_cable='' out cores
    [[ $way == cable ]] && near_cable="'${addr[near]}'" far_cable="'${addr[f]}'"
    far=${box[f]}
    pid=$(ssh "$far" "cd '$dir' && { nohup timeout 90 ./ragon-link-cable-bench serve '${addr[f]}' 7453 5453.key 5453.peers \
        $far_cable >5453.far 2>&1 </dev/null & echo \$!; }") || return
    out=$(ssh "${box[near]}" "cd '$dir' && timeout 120 ./ragon-link-cable-bench check '${addr[f]}' 7453 5453.key 5453.peers \
        $near_cable") || { echo "the check failed: $out" >&2; stop >&2; return 1; }
    cores=$(stop)
    python3 -c 'import json, sys
a, b = json.loads(sys.argv[1]), json.loads(sys.argv[2])
print(json.dumps({"from": int(sys.argv[3]) + 1, "way": sys.argv[4], **a, **b}))' "$out" "$cores" "$near" "$way"
}

proof() {
    local i pair from ways way
    for i in 0 1; do
        ssh-keygen -q -t ed25519 -N '' -C '' -f "$tmp/$i" || return
    done
    for i in 0 1; do
        scp -q "$tmp/$i" "${box[i]}:$dir/5453.key" && scp -q "$tmp/$((1 - i)).pub" "${box[i]}:$dir/5453.peers" || return
    done
    for pair in 1 2 3 4 5; do
        ways=(tls cable)
        ((pair % 2)) || ways=(cable tls)
        for from in 0 1; do
            for way in "${ways[@]}"; do
                check "$from" $((1 - from)) "$way" >>"$tmp/lines" || return  # no pipe: stop() needs the far end's pid
                tail -n 1 "$tmp/lines"
            done
        done
    done
    python3 - "$tmp/lines" <<'PY'
import json, statistics, sys
rows = [json.loads(line) for line in open(sys.argv[1])]
cols = {"Gbit/s": lambda r: r["goodput_Gbit_s"], "near cores": lambda r: r["near_cores"],
        "far cores": lambda r: r["far_cores"]}
for size in ("4KiB", "32KiB", "128KiB"):
    for p in ("p50", "p99"):
        cols[f"{size} {p} us"] = lambda r, size=size, p=p: r[f"step_{size}"][f"{p}_us"]
print("| from | way | " + " | ".join(cols) + " |\n|" + "---|" * (len(cols) + 2))
for start in (1, 2):
    for way in ("tls", "cable"):
        mine = [r for r in rows if r["from"] == start and r["way"] == way]
        cells = []
        for value in cols.values():
            v = [value(r) for r in mine]
            cells.append(f"{statistics.median(v):.2f} ({min(v):.2f} to {max(v):.2f})")
        print(f"| {start} | {way} | " + " | ".join(cells) + " |")
wrong = [r for r in rows if r["by_cable"] != (r["way"] == "cable")]
for r in wrong:
    print(f"{r['way']} check, by_cable={r['by_cable']}: {r['cable_why']}")
sys.exit(len(rows) != 20 or bool(wrong))
PY
}

result=FAIL
proof && result=PASS
printf 'RUN-RESULT issue=5453 result=%s platform=Linux head=%s needs=two-nodes\n' "$result" "$head"
[[ $result == PASS ]]
