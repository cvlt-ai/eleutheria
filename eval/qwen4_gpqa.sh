#!/usr/bin/env bash
# Overnight GPQA paired-regression run for the arete paper: BASE vs ActGRA step-5828.
# One Maya-stop; base run, finetuned run, paired summary -- logged, morning-readable.
#
# PREREQ: data/gpqa_items.jsonl built by gpqa_fetch.py (GPQA is GATED on HF;
#         grant access at the dataset page, then fetch once).
# REQUIRES all three GPUs free. Stop llama-server first; restart when done.
# (CUDA_VISIBLE_DEVICES can be set externally to override — but note: 0,2 makes
# accelerate's planner disk-offload the model onto meta tensors. 0,1,2 is the
# proven configuration: body onto two cards, PLE table straight to cpu.)
#
# Run:    bash qwen4_gpqa.sh
# Logs:   runs/arete-qwen4-gpqa/{run_base.log, run_ft.log, paired_summary.txt}
set -euo pipefail
cd /home/user/pocketrl
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2}"
NGPU=$(awk -F',' '{print NF}' <<<"$CUDA_VISIBLE_DEVICES")
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

PY=/home/user/anaconda3/envs/pocketrl/bin/python
BASE=/home/user/models/qwen4-35b-text
FT=/home/user/pocketrl/runs/arete-qwen4-acc3/step-005828
ITEMS=/home/user/pocketrl/data/gpqa_items.jsonl
OUTDIR=/home/user/pocketrl/runs/arete-qwen4-gpqa

[ -f "$ITEMS" ] || { echo "MISSING: $ITEMS -- run gpqa_fetch.py first (gated dataset; see its docstring)"; exit 1; }
[ -d "$FT" ] || { echo "MISSING checkpoint: $FT"; exit 1; }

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
echo "[orch] 1/3 base model (text-only conversion) ..."
"$PY" gpqa_run.py --items "$ITEMS" --checkpoint "$BASE" --tokenizer "$BASE" \
  --gpus "$NGPU" --out "$OUTDIR/gpqa_base.jsonl" 2>&1 | tee "$OUTDIR/run_base.log"
echo "[orch] 2/3 finetuned step-5828 ..."
"$PY" gpqa_run.py --items "$ITEMS" --checkpoint "$FT" --tokenizer "$BASE" \
  --gpus "$NGPU" --out "$OUTDIR/gpqa_ft.jsonl" 2>&1 | tee "$OUTDIR/run_ft.log"
echo "[orch] 3/3 paired summary ..."
"$PY" gpqa_run.py --compare "$OUTDIR/gpqa_base.jsonl" "$OUTDIR/gpqa_ft.jsonl" \
  2>&1 | tee "$OUTDIR/paired_summary.txt"
echo "[orch] DONE -- morning summary: $OUTDIR/paired_summary.txt"