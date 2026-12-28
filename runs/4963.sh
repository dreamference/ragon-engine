#!/usr/bin/env bash
# est_minutes=8
set -eu
cd "$(dirname "$0")/.."
head=$(git rev-parse HEAD)
build=$(mktemp -d)
finish() {
  code=$?
  trap - EXIT
  rm -rf -- "$build"
  result=FAIL
  if [[ $code == 0 ]]; then result=PASS; fi
  printf 'RUN-RESULT issue=4963 result=%s platform=%s head=%s needs=none\n' "$result" "$(uname -s)" "$head"
  [[ $result == PASS ]]
}
trap finish EXIT
cmake -S . -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER= \
  -DRAGON_GRAMMAR=OFF -DPython3_EXECUTABLE="$(command -v python3)"
cmake --build "$build" --parallel 2 --target ragon-link-probe ragon-pair-cli-tests \
  ragon-pair-cli-windows-tests ragon-link-tests ragon-pair-tests ragon-memory-guard-tests
python3 tests/tools/openssl_subject.py
ctest --test-dir "$build" --no-tests=error --output-on-failure -R '^(memory_guard|advisor_pair_cli|link_probe_cli)$'
"$build/ragon-link-tests" ping_pong
for case in listen-in-use release-log reuse-restore-fail reuse-pair-stores; do
  "$build/ragon-pair-tests" "$case"
done
