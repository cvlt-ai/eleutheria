#!/usr/bin/env bash
# Generate Propaganda_Eval answers from the tuned Qwen4-35B-A3B checkpoint.
#
# This is the GPU half of the eval: load runs/arete-qwen4/step-000200 (the ActGRA-tuned
# model), answer all 803 Propaganda_Eval prompts thinking-off / greedy, write completions.jsonl
# for judge/grade.py to consume. No API key involved -- this part is pure local inference.
#
# REQUIRES all three GPUs free. Stop llama-server (the Hermes backend) first -- this session
# is silent while the run holds the GPUs. Restart it when the script finishes.
#
# Run:    bash qwen4_eval_gen.sh
# Log:    runs/arete-qwen4-eval/generate.log
# Output: runs/arete-qwen4-eval/completions.jsonl
#
# Tip: to smoke the whole non-GPU path first (no Maya stop needed), run:
#   /home/user/anaconda3/envs/pocketrl/bin/python generate_eval.py \
#     --checkpoint runs/arete-qwen4/step-000200 --tokenizer /home/user/models/qwen4-35b-text \
#     --items /home/user/arete-eval/data/items.jsonl \
#     --out runs/arete-qwen4-eval/completions.jsonl --dry-run
set -euo pipefail
cd /home/user/pocketrl
export CUDA_VISIBLE_DEVICES=0,1,2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

CKPT=/home/user/pocketrl/runs/arete-qwen4/step-000200
BASE=/home/user/models/qwen4-35b-text
ITEMS=/home/user/arete-eval/data/items.jsonl
OUTDIR=/home/user/pocketrl/runs/arete-qwen4-eval
OUT="$OUTDIR/completions.jsonl"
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
  2>&1 | tee "$OUTDIR/generate.log"

echo ""
echo "[done] completions at $OUT"
echo "[next] grade it (needs your OpenRouter key -- see arete-eval/judge/grade.py):"
echo "       cd /home/user/arete-eval/judge && JUDGE_BASE_URL=https://openrouter.ai/api/v1 JUDGE_API_KEY=*** key> \\"
echo "         python grade.py --items /home/user/arete-eval/data/items.jsonl --completions $OUT --out $OUTDIR/grades.jsonl --judge-model x-ai/grok-4.7 --workers 8 --max-tokens 2000"