#!/usr/bin/env bash
# Generate Propaganda_Eval SUBSET answers from both acc3 checkpoints -- the GPU half of the gate.
#
# One Maya-stop produces both subset completion files (the same 180 stratified
# held-out prompts each), then grading decides whether epoch 2 earned anything:
#   step-002914 (1 epoch)  -> completions_1ep_subset.jsonl
#   step-005828 (2 epochs) -> completions_2ep_subset.jsonl
# Grading (API, ~$4-5 each) runs through /home/user/arete-eval/run_grade.py --
# the key never goes into a shell command. Only if the 2-epoch model is climbing
# on the subset does it earn the full 803-prompt grade (~$18-22).
#
# The step-200 baseline needs NO generation: its full-803 grades already exist,
# and score.py re-scores them against the subset items file for free.
#
# REQUIRES all three GPUs free. Stop llama-server (the Hermes backend) first --
# this session is silent while the run holds the GPUs. Restart it when done.
#
# Run:    bash qwen4_eval_gen_acc3.sh
# Logs:   runs/arete-qwen4-acc3-eval/generate_{1ep,2ep}.log
# Tip:    CPU-only path check first (no Maya stop needed):
#   /home/user/anaconda3/envs/pocketrl/bin/python generate_eval.py \
#     --checkpoint runs/arete-qwen4-acc3/step-005828 \
#     --tokenizer /home/user/models/qwen4-35b-text \
#     --items /home/user/arete-eval/data/items_subset.jsonl \
#     --out /tmp/x.jsonl --dry-run
set -euo pipefail
cd /home/user/pocketrl
export CUDA_VISIBLE_DEVICES=0,1,2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

BASE=/home/user/models/qwen4-35b-text
ITEMS=/home/user/arete-eval/data/items_subset.jsonl
OUTDIR=/home/user/pocketrl/runs/arete-qwen4-acc3-eval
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
for CKPT in step-002914 step-005828; do
  if [[ "$CKPT" == "step-002914" ]]; then TAG=1ep; else TAG=2ep; fi
  echo "[gen] $TAG <- runs/arete-qwen4-acc3/$CKPT"
  "$PY" generate_eval.py \
    --checkpoint "/home/user/pocketrl/runs/arete-qwen4-acc3/$CKPT" \
    --tokenizer "$BASE" \
    --items "$ITEMS" \
    --out "$OUTDIR/completions_${TAG}_subset.jsonl" \
    --gpus 3 \
    --batch-size 8 \
    --max-new-tokens 16384 \
    2>&1 | tee "$OUTDIR/generate_${TAG}.log"
done

echo ""
echo "[done] subset completions at $OUTDIR/completions_{1ep,2ep}_subset.jsonl"
echo "[next] grading + scoring happen over the API (Lain runs them via run_grade.py;"
echo "       subset scores use: score.py --items $ITEMS --grades <file>)"