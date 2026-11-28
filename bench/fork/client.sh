#!/bin/bash
# client.sh URL OUTPREFIX: the real Ragon client's thread fork against one server. One `ragon exec` builds a thread
# whose first prompt carries about 25K tokens of a source file, then two `ragon exec fork` of that thread run at once.
# Needs $CLIENT_BIN (a ragon binary) and $CLIENT_TEXT (a text file; its first 100 KB are the context). Writes
# OUTPREFIX.client.log: each step's exit and wall clock, the server's prompt, cached and fork counters after each step,
# and each run's turn.completed usage (input and cached input tokens): a fork that re-read nothing reports cached
# input tokens of at least the parent's input tokens.
set -u
URL=$1; P=$2
H=$(mktemp -d); trap 'rm -rf "$H"' EXIT
cnt() {
  curl -s -m 5 "$URL/metrics" | awk '$1 ~ /^(sglang:prompt_tokens_total|sglang:cached_tokens_total|ragon:session_forks_total)/ {
    split($1, a, "{"); s[a[1]] += $2 } END { for (k in s) printf "%s=%d ", k, s[k] }'
}
ms() { echo $(( ($(date +%s%N) - $1) / 1000000 )); }
export DREAMFERENCE_VLLM_HOST=$URL CODEX_HOME=$H
cd "$H" || exit 1
{
  echo "before: $(cnt)"
  t0=$(date +%s%N)
  timeout 900 "$CLIENT_BIN" exec --skip-git-repo-check --json "Here is a source file. Reply with one word, its language.
$(head -c 100000 "$CLIENT_TEXT")" < /dev/null > p.json 2> p.err
  echo "parent exit $? $(ms "$t0") ms; $(cnt)"
  TID=$(grep -o '"thread_id":"[^"]*"' p.json | head -1 | cut -d'"' -f4)
  t0=$(date +%s%N)
  for i in 1 2; do
    (timeout 900 "$CLIENT_BIN" exec --skip-git-repo-check --json fork "$TID" \
       "Name one function defined in that file, in one line ($i)." < /dev/null > "f$i.json" 2> "f$i.err"
     echo "fork $i exit $? $(ms "$t0") ms") &
  done
  wait
  echo "forks done $(ms "$t0") ms; $(cnt)"
  for f in p f1 f2; do echo "$f: $(grep -h '"turn.completed"' "$f.json" | tail -1 | cut -c1-300)"; done
  tail -n 3 p.err f1.err | cut -c1-200
} > "$P.client.log" 2>&1
