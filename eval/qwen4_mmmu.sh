#!/usr/bin/env bash
# Overnight PAIRED MMMU vision eval for the arete paper: ORIGINAL multimodal
# (HF-cache snapshot AS SHIPPED -- transformers registers a shard-concat
# WeightConverter for the PLE n-gram table (alias qwen4_moe_text ->
# qwen4_exp_text), so the 128 shard keys assemble natively at load. Do NOT
# add a merged key: it collides with the converter's target -- verified
# 2026-12-09, [10000224,128] ghost mismatch.) vs FINETUNED + restored vision.
#
# 300-item stratified MCQ subset (10/subject, seed 42), thinking-off, greedy,
# batch 1 (ragged batched templates fail without padding; M-RoPE punishes the
# wrong pad side), exact-match letter scoring -- $0 judge. ~3-5 h total.
#
#   1/3 original  -> mmmu/runs/mmmu_original.jsonl
#   2/3 finetuned -> mmmu/runs/mmmu_finetuned_vision.jsonl
#   3/3 paired summary (accuracy, delta, flips, McNemar, per-subject)
#
# Context: the 10-probe synthetic set scored 10/10 (finetuned) and 10/10 at
# adequate budget (original backend). MMMU is the real-benchmark check.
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
echo "[orch] 1/3 ORIGINAL multimodal (thinking-off, batch 1) ..."
"$PY" mmmu_run.py --items "$ITEMS" --checkpoint "$ORIGINAL" \
  --out "$OUTDIR/mmmu_original.jsonl" --gpus "$NGPU" 2>&1 | tee "$OUTDIR/run_original.log"

echo "[orch] 2/3 FINETUNED + restored vision ..."
"$PY" mmmu_run.py --items "$ITEMS" --checkpoint "$FINETUNED" \
  --out "$OUTDIR/mmmu_finetuned_vision.jsonl" --gpus "$NGPU" 2>&1 | tee "$OUTDIR/run_finetuned_vision.log"

echo "[orch] 3/3 paired summary ..."
"$PY" mmmu_run.py --compare "$OUTDIR/mmmu_original.jsonl" "$OUTDIR/mmmu_finetuned_vision.jsonl" \
  2>&1 | tee "$OUTDIR/paired_summary.txt"

echo "[orch] DONE -- morning: $OUTDIR/paired_summary.txt"