#!/usr/bin/env bash
# Two full 803-prompt judge re-passes of the Propaganda_Eval grade for the
# arete paper: measures judge-side run-to-run variability of the finetuned
# model's score, so the parity claim reports its own sigma instead of guessing.
#
# Completions are fixed (greedy, banked) -> API-only: no GPU, no llama-server
# stop, the chat session stays alive. Chain: pass 2 -> balance gate -> pass 3
# -> 3-pass summary (judge_reruns_summary.py -> judge_reruns/summary.txt).
#
# Budget: ~$21 per pass; started with $54.80 (2026-12-08). Gate: pass 3 only
# starts if balance >= $12 after pass 2. 5 workers (the proven rate; 12 caused
# 429 storms). grade.py resumes per --out file, so a killed pass can be
# re-run with the same command.
set -uo pipefail

EVAL=/home/user/pocketrl/runs/arete-qwen4-acc3-eval
AE=/home/user/arete-eval
PY=/home/user/anaconda3/envs/pocketrl/bin/python
ITEMS=$AE/data/items.jsonl
COMPL=$EVAL/completions_2ep_full.jsonl
LOGDIR=$EVAL/judge_reruns
mkdir -p "$LOGDIR"

N=$(wc -l < "$COMPL" 2>/dev/null || echo 0)
[ "$N" -eq 803 ] || echo "[orch] WARNING: completions file has $N rows (expected 803)"

balance() {
  "$PY" - <<'EOF'
import json, urllib.request
from pathlib import Path
key = Path("/home/user/.config/arete_judge_key").read_text().strip()
req = urllib.request.Request("https://openrouter.ai/api/v1/credits",
                             headers={"Authorization": f"Bearer {key}"})
with urllib.request.urlopen(req, timeout=20) as r:
    d = json.load(r)["data"]
print(f"{d['total_credits'] - d['total_usage']:.2f}")
EOF
}

run_pass() {  # $1 = out jsonl, $2 = log
  "$PY" "$AE/run_grade.py" --items "$ITEMS" --completions "$COMPL" \
    --out "$1" --judge-model x-ai/grok-4.7 --max-tokens 2000 --workers 5 \
    > "$2" 2>&1
  echo "[orch] pass exit=$? -> $2"
}

echo "[orch] balance before: \$$(balance)"
echo "[orch] pass 2/3 -> grades_2ep_full_run2.jsonl (5 workers, ~\$21, ~1.5-3 h)"
run_pass "$EVAL/grades_2ep_full_run2.jsonl" "$LOGDIR/grade_run2.log"

B=$(balance)
echo "[orch] balance after pass 2: \$$B"
GATE=$("$PY" -c "print(1 if float('$B') < 12.0 else 0)")
if [ "$GATE" = "1" ]; then
  echo "[orch] BALANCE GATE: \$$B < \$12 -- NOT starting pass 3; summarizing what exists"
else
  echo "[orch] pass 3/3 -> grades_2ep_full_run3.jsonl"
  run_pass "$EVAL/grades_2ep_full_run3.jsonl" "$LOGDIR/grade_run3.log"
fi

echo "[orch] 3-pass summary -> $LOGDIR/summary.txt"
"$PY" "$AE/judge_reruns_summary.py" > "$LOGDIR/summary.txt" 2>&1
cat "$LOGDIR/summary.txt"
echo "[orch] DONE"