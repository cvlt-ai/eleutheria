#!/usr/bin/env bash
# Generate the FULL 803-prompt Propaganda_Eval answers from the 2-epoch checkpoint
# (step-5828). This is the GPU half of the full grade -- the number we set beside
# arete-27b's 2.98 / 0.9%.
#
# No API cost -- pure local inference. The grading (~$20-22, API) runs AFTER, through
# /home/user/arete-eval/run_grade.py, against the remaining ~$30.76 of credits.
#
# REQUIRES all three GPUs free. Stop llama-server (the Hermes backend) first -- this
# session is silent while the run holds the GPUs (~1 hour). Restart it when done, then
# tell Lain to grade. Resumable: if it stops, re-run and it continues where it left off.
#
# Run:    bash qwen4_eval_gen_full_acc3.sh
# Log:    runs/arete-qwen4-acc3-eval/generate_2ep_full.log
# Out:    runs/arete-qwen4-acc3-eval/completions_2ep_full.jsonl
set -euo pipefail
cd /home/user/pocketrl
export CUDA_VISIBLE_DEVICES=0,1,2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

CKPT=/home/user/pocketrl/runs/arete-qwen4-acc3/step-005828
BASE=/home/user/models/qwen4-35b-text
ITEMS=/home/user/arete-eval/data/items.jsonl
OUTDIR=/home/user/pocketrl/runs/arete-qwen4-acc3-eval
OUT="$OUTDIR/completions_2ep_full.jsonl"
PY=/home/user/anaconda3/envs/pocketrl/bin/python

# sanity: refuse to start if a GPU is still heavily occupied (llama-server left running)
"$PY" - <<'EOF'
import torch
for i in range(torch.cuda.device_count()):
    free, total = torch.cuda.mem_get_info(i)
    status = "OK" if free > 40 * 2**30 else "OCCUPIED"
    print(f"gpu{i} {torch.cuda.get_device_name(i)}: {free/2**30:.1f}/{total/2**30:.1f} GiB free  [{status}]")
    if free <= 40 * 2**30:
        raise SystemExit("a GPU is still occupied -- stop llama-server (and anything else on the GPUs) first")
EOF

mkdir -p "$OUTDIR"
"$PY" generate_eval.py \
  --checkpoint "$CKPT" \
  --tokenizer "$BASE" \
  --items "$ITEMS" \
  --out "$OUT" \
  --gpus 3 \
  --batch-size 8 \
  --max-new-tokens 16384 \
  2>&1 | tee "$OUTDIR/generate_2ep_full.log"

echo ""
echo "[done] full-803 completions at $OUT"
echo "[next] grading runs via /home/user/arete-eval/run_grade.py (5 workers, max-tokens 2000)"