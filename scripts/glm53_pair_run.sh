#!/bin/bash
# Rungs e and f of the advisor ladder (docs/glm53-advisor-seq.md): GLM-5.3-Flash over two boxes joined by the stage
# link, every reference prompt at each reasoning effort, greedy; then, given the rented reference, the comparison.
#
#   scripts/glm53_pair_run.sh --box0 SSH0 --box1 SSH1 --addr1 ADDR --dir DIR --ckpt CKPT --out LOCAL_DIR
#       [--cut 24] [--efforts low,high] [--port 18210] [--max-seconds S] [--only ID,...]
#       [--weights bf16|w8]
#       [--compare REPO --refs REFS]
#
# SSH0, SSH1: how this machine reaches the two boxes (ssh names). ADDR: stage 1's address as stage 0 dials it.
# DIR (on both boxes): ragon-glm53-pair, prompts.jsonl, tokenizer.json, the link keys k0 (box 0) and k1 (box 1) and
# the peer files peers0 (box 1's public key) and peers1 (box 0's); advisor setup writes these from the node pairing.
# CKPT (on both boxes): the checkpoint directory. Stage 0 = layers 0..cut-1 with the embedding on box 0, stage 1 =
# the rest with the head on box 1. Answers go to DIR/pair.jsonl on box 0 and are copied to LOCAL_DIR; a run
# resumes where the last stopped, but only with the same binary, checkpoint, cut and budgets: stage 0 refuses a
# pair.jsonl of another run (exit 5, nothing copied or compared; move DIR/pair.jsonl away to start over). --max-seconds bounds one block (stage 0 starts no answer after it; exit 4 while
# answers are left). --weights goes to both stages: bf16 (the default), the checkpoint's BF16 matrices as stored, or
# w8, at 8 bits a weight: writes about 1.4 times as fast, reads long prompts 3 % slower and takes 2.6 to 3 GiB less
# memory a box (docs/glm53-advisor-seq.md section 6). --compare REPO --refs REFS runs REPO/tests/tools/glm53_ref/compare.py per effort (exit 1: a BUG).
# Each stage needs its whole weights in memory (about 95 GB): free the boxes first.
set -euo pipefail

cut=24 efforts=low,high port=18210 max_seconds=0 only="" compare="" refs="" weights=bf16
while [ $# -gt 0 ]; do
  case "$1" in
    --help) sed -n '2,/^set /s/^# \{0,1\}//p' "${BASH_SOURCE[0]}"; exit 0 ;;
    --box0) box0=$2 ;; --box1) box1=$2 ;; --addr1) addr1=$2 ;; --dir) dir=$2 ;; --ckpt) ckpt=$2 ;;
    --out) out=$2 ;; --cut) cut=$2 ;; --efforts) efforts=$2 ;; --port) port=$2 ;; --max-seconds) max_seconds=$2 ;;
    --only) only=$2 ;; --weights) weights=$2 ;; --compare) compare=$2 ;; --refs) refs=$2 ;;
    *) echo "unknown argument $1" >&2; exit 64 ;;
  esac
  shift 2
done
for v in box0 box1 addr1 dir ckpt out; do
  [ -n "${!v:-}" ] || { echo "--$v is required" >&2; exit 64; }
done
# The value becomes part of both remote commands.
case "$weights" in bf16 | w8) ;; *) echo "--weights must be bf16 or w8" >&2; exit 64 ;; esac
# Both remote stages take their topology from the orchestrator's settings.
shared=$(python3 "$(dirname "${BASH_SOURCE[0]}")/advisor_pair_launch.py" --print-enabled)
stage_command=./ragon-glm53-pair
if [[ $shared == on ]]; then
  [[ $cut =~ ^[1-9][0-9]*$ ]] || { echo "--cut must be a positive layer index" >&2; exit 64; }
  stage_command="env RAGON_ADVISOR_WINDOWS_PAIR=1 ./ragon-glm53-pair --stage-cuts $cut"
fi
mkdir -p "$out"
layers=$(ssh "$box0" "python3 -c 'import json,sys; c=json.load(open(sys.argv[1])); print(c.get(\"text_config\", c)[\"num_hidden_layers\"])' $ckpt/config.json")
last=$((layers - 1))
only_arg=${only:+--only $only}

echo "== renders against the reference's token ids"
ssh "$box0" "cd $dir && ./ragon-glm53-pair --check-render --prompts prompts.jsonl --tokenizer tokenizer.json --efforts $efforts" | tail -n 1

stage0="$stage_command --ckpt $ckpt --stage 0 --layers 0-$((cut - 1)) --peer $addr1:$port \
--link-key k0 --link-peers peers0 --prompts prompts.jsonl --tokenizer tokenizer.json --efforts $efforts $only_arg \
--weights $weights --question-wait 900 --max-seconds $max_seconds --out pair.jsonl"
stage1="$stage_command --ckpt $ckpt --stage 1 --layers $cut-$last --listen $port --weights $weights --link-key k1 --link-peers peers1"
if [[ $shared == on ]]; then
  ssh "$box0" "cd $dir && $stage0 --preflight-only"
  ssh "$box1" "cd $dir && $stage1 --preflight-only"
fi

echo "== stage 1: layers $cut-$last on $box1"
s1=$(ssh "$box1" "cd $dir || exit 1; setsid nohup $stage1 > stage1.log 2>&1 < /dev/null & echo \$!")
stop_stage1() { ssh "$box1" "kill $s1 2>/dev/null || true"; }
trap stop_stage1 EXIT
ssh "$box1" "timeout 900 bash -c 'until grep -q listening $dir/stage1.log; do kill -0 $s1 || exit 1; sleep 2; done'" || {
  echo "stage 1 did not start:" >&2; ssh "$box1" "tail -n 5 $dir/stage1.log" >&2; exit 2; }
ssh "$box1" "head -n 1 $dir/stage1.log"

rc=0
echo "== stage 0: layers 0-$((cut - 1)) on $box0, efforts $efforts"
ssh "$box0" "cd $dir && $stage0 2>> stage0.log" || rc=$?
ssh "$box0" "tail -n 3 $dir/stage0.log"
if [ "$rc" = 5 ]; then
  echo "stage 0 refused the run (above): nothing copied or compared" >&2
  exit 5
fi
scp -q "$box0:$dir/pair.jsonl" "$box0:$dir/stage0.log" "$out/"
scp -q "$box1:$dir/stage1.log" "$out/"
if [ -n "$compare" ] && [ -n "$refs" ]; then
  echo "== rung f: the answers against the rented reference"
  scp -q "$box0:$dir/tokenizer.json" "$out/"
  python3 "$compare/tests/tools/glm53_ref/compare.py" --refs "$refs" --tokenizer "$out/tokenizer.json" \
    --engine "$out/pair.jsonl" --json "$out/compare.json" | tail -n 8 || rc=1
fi
exit $rc
