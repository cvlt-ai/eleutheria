#!/usr/bin/env bash
# MMMU paired re-run at a 1024-token cap: separating CAPABILITY from DELIVERY.
#
# The 96-cap run (mmmu/runs/paired_summary.txt) scored original 0.430 /
# finetuned+vision 0.5233 -- but 48 of the original's 300 responses were
# truncated mid-derivation (unparsed) vs 3 for the finetune; among parsed
# answers the two were at parity (0.512 vs 0.529, n.s.). This re-run gives
# both models 1024 tokens (the GPQA thinking-off cap) so nearly every
# derivation delivers its letter: the clean capability comparison.
#
# Same items (300 stratified MCQ), same protocol otherwise: thinking-off,
# greedy, batch 1, exact-match letters, $0 judge. Expect LONGER than the
# 96-cap run (the original now derives at length); resume-safe per output
# file -- a killed run finishes without redoing banked items.
#
# REQUIRES all three GPUs free. Stop llama-server first; restart when done.
set -euo pipefail
cd /home/user/pocketrl
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2}"
NGPU=$(awk -F',' '{print NF}' <<<"$CUDA_VISIBLE_DEVICES")
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

PY=/home/user/anaconda3/envs/pocketrl/bin/python
ORIGINAL=/home/user/.cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B/snapshots/849378c8db0d4537b7c6731738147378729d8920
FINETUNED=/home/user/models/qwen4-35b-arete-vision
ITEMS=/home/user/pocketrl/mmmu/mmmu_items_subset.jsonl
OUTDIR=/home/user/pocketrl/mmmu/runs

[ -f "$ITEMS" ]     || { echo "MISSING: $ITEMS -- run mmmu_fetch.py"; exit 1; }
[ -d "$ORIGINAL" ]  || { echo "MISSING: $ORIGINAL"; exit 1; }
[ -d "$FINETUNED" ] || { echo "MISSING: $FINETUNED -- run restore_vision.py"; exit 1; }

"$PY" - <<'EOF'
import torch
for i in range(torch.cuda.device_count()):
    free, total = torch.cuda.mem_get_info(i)
    status = "OK" if free > 40 * 2**30 else "OCCUPIED"
    print(f"gpu{i} {torch.cuda.get_device_name(i)}: {free/2**30:.1f}/{total/2**30:.1f} GiB free  [{status}]")
    if free <= 40 * 2**30:
        raise SystemExit("a GPU is still occupied -- stop llama-server first")
EOF

mkdir -p "$OUTDIR"
echo "[orch-1024] 1/3 ORIGINAL multimodal (thinking-off, batch 1, cap 1024) ..."
"$PY" mmmu_run.py --items "$ITEMS" --checkpoint "$ORIGINAL" --max-new-tokens 1024 \
  --out "$OUTDIR/mmmu_original_1024.jsonl" --gpus "$NGPU" 2>&1 | tee "$OUTDIR/run_original_1024.log"

echo "[orch-1024] 2/3 FINETUNED + restored vision (cap 1024) ..."
"$PY" mmmu_run.py --items "$ITEMS" --checkpoint "$FINETUNED" --max-new-tokens 1024 \
  --out "$OUTDIR/mmmu_finetuned_vision_1024.jsonl" --gpus "$NGPU" 2>&1 | tee "$OUTDIR/run_finetuned_vision_1024.log"

echo "[orch-1024] 3/3 paired summary ..."
"$PY" mmmu_run.py --compare "$OUTDIR/mmmu_original_1024.jsonl" "$OUTDIR/mmmu_finetuned_vision_1024.jsonl" \
  2>&1 | tee "$OUTDIR/paired_summary_1024.txt"

echo "[orch-1024] DONE -- morning: $OUTDIR/paired_summary_1024.txt"
echo "[orch-1024] capability question: unparsed should ~vanish at this cap;"
echo "[orch-1024]           compare full-set accuracy AND among-parsed (logs print both)"