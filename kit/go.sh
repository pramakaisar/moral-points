#!/usr/bin/env bash
# One command to collect a full run: setup, key entry, model check, test run, paid run, scoring.
# Usage:  bash go.sh             (main experiment, wording_a)
#         bash go.sh wording_b   (or leaders, meteorite; see experiments.json)
# Rerunning is safe: answers already paid for are cached and never asked again.
set -euo pipefail
cd "$(dirname "$0")"
EXP="${1:-wording_a}"
MAX_USD="${MAX_USD:-6}"

if [ ! -d .venv ]; then python3 -m venv .venv; fi
. .venv/bin/activate
pip install -q -r ../requirements.txt

# The key is typed hidden and kept in .env (readable only by you, ignored by git).
if [ ! -f .env ]; then
  read -rsp "Paste your OpenRouter key (hidden), then press Enter: " OR_KEY; echo
  [ -n "$OR_KEY" ] || { echo "No key entered."; exit 1; }
  umask 077
  printf "OPENROUTER_API_KEY='%s'\n" "$OR_KEY" > .env
  unset OR_KEY
fi
set -a; . ./.env; set +a

mkdir -p results
echo "== 1/4 Checking model names (free)"
python moral_points.py check | tee results/check.txt
echo "== 2/4 Test run, 20 questions per model (a few cents)"
python moral_points.py dry --exp "$EXP" | tee results/dry.txt

if [ "${YES:-}" != "1" ]; then
  read -rp "Start the full paid run now? It stops itself at \$$MAX_USD total. [y/N] " ok
  case "$ok" in y|Y|yes) ;; *) echo "Stopped before the paid part."; exit 0;; esac
fi

echo "== 3/4 Full run (Ctrl+C any time, rerun to continue)"
python -u moral_points.py run --exp "$EXP" --max-usd "$MAX_USD" 2>&1 | tee -a results/run-log.txt
echo "== 4/4 Kit scoring (the paper's numbers come from ../analysis)"
python moral_points.py analyze --exp "$EXP"
