#!/usr/bin/env bash
# usage: run_and_check.sh "RESULT line to be found" command [arguments]
# Runs the command, shows its output, and stops with an error if the command fails
# or if no line of the whole output begins with the expected text.
set -euo pipefail
expected="$1"; shift
log="$(mktemp)"
"$@" 2>&1 | tee "$log"
awk -v e="$expected" 'index($0, e) == 1 { found = 1 } END { exit !found }' "$log" || { echo "MISSING: $expected"; exit 1; }
echo "found: $expected"
