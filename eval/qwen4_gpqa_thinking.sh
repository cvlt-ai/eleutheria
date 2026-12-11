#!/usr/bin/env bash
# Overnight GPQA experiment chain for the arete paper (one Maya-stop):
#   1/4 dose check: 1-epoch ckpt (step-002914), thinking-OFF      (~20-30 min)
#   2/4 base model, thinking-ON (effort high)                     (~2-5 h)
#   3/4 finetuned step-5828, thinking-ON                          (~2-5 h)
#   4/4 paired summary (thinking-ON pair)
# Total ~5-11 h. Morning answers:
#   runs/arete-qwen4-gpqa/paired_summary_thinking.txt  (style-vs-capability)
#   runs/arete-qwen4-gpqa/dose_1ep_vs_base.txt         (dose-response)
#
# Context: the thinking-OFF pair measured base 0.697 / ft 0.540 (delta -0.157, v2 ruler).
# Of 51 genuine flips: 22 bare-letter guesses, 29 wrong derivations (base derived at
# mean 1423 chars on those items, ft at 506). Chemistry -0.16, Physics -0.20, Biology flat.
# This chain tests: does reasoning-on recover the finetuned model (style), or do the
# wrong derivations persist (capability)?
#
# OOM postmortem (2026-12-08): the first thinking-ON attempt died at item 121/198.
# The QSA indexer's prefill scores are [B,H,H,Lq,Lk] -- ~7.2 GiB at batch 8 / L~468 /
# H=32 -- on the DISPLAY card, whose compositor memory (~2-5 GiB, unattributed) eats
# part of the 12 GiB load margin. Fix: batch 4 (indexer peak ~3.6 GiB) +
# del/empty_cache between batches. DO NOT raise --gpu-margin-gib to compensate:
# margin 16 starved the LOAD plan (budget 3x31.4 GiB vs body ~68 + PLE ~41) and
# accelerate disk-offloaded 52 params onto meta -- the meta-guard caught it.
# Margin 12 is the proven load config. Completed items are banked; re-running the
# same command RESUMES, and fully-banked steps are now true no-ops (the resume
# check happens BEFORE model load).
#
# REQUIRES all three GPUs free. Stop llama-server first; restart when done.
set -euo pipefail
cd /home/user/pocketrl
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2}"
NGPU=$(awk -F',' '{print NF}' <<<"$CUDA_VISIBLE_DEVICES")
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

PY=/home/user/anaconda3/envs/pocketrl/bin/python
BASE=/home/user/models/qwen4-35b-text
FT=/home/user/pocketrl/runs/arete-qwen4-acc3/step-005828
FT1EP=/home/user/pocketrl/runs/arete-qwen4-acc3/step-002914
ITEMS=/home/user/pocketrl/data/gpqa_items.jsonl
OUTDIR=/home/user/pocketrl/runs/arete-qwen4-gpqa

[ -f "$ITEMS" ] || { echo "MISSING: $ITEMS -- run gpqa_fetch.py first"; exit 1; }
[ -d "$FT" ]    || { echo "MISSING checkpoint: $FT"; exit 1; }
[ -d "$FT1EP" ] || { echo "MISSING checkpoint: $FT1EP"; exit 1; }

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

echo "[orch] 1/4 dose check: 1-epoch ckpt, thinking-off (~20-30 min) ..."
"$PY" gpqa_run.py --items "$ITEMS" --checkpoint "$FT1EP" --tokenizer "$BASE" \
  --gpus "$NGPU" --out "$OUTDIR/gpqa_1ep.jsonl" 2>&1 | tee "$OUTDIR/run_1ep.log"
if [ -f "$OUTDIR/gpqa_base_rescored.jsonl" ]; then
  "$PY" gpqa_run.py --compare "$OUTDIR/gpqa_base_rescored.jsonl" "$OUTDIR/gpqa_1ep.jsonl" \
    2>&1 | tee "$OUTDIR/dose_1ep_vs_base.txt"
else
  echo "[orch] WARNING: gpqa_base_rescored.jsonl missing -- skipping dose compare" \
    | tee "$OUTDIR/dose_1ep_vs_base.txt"
fi

echo "[orch] 2/4 base model, thinking-ON (~2-5 h) ..."
"$PY" gpqa_run.py --items "$ITEMS" --checkpoint "$BASE" --tokenizer "$BASE" \
  --thinking-on --max-new-tokens 8192 --batch-size 4 --gpus "$NGPU" \
  --out "$OUTDIR/gpqa_base_think.jsonl" 2>&1 | tee "$OUTDIR/run_base_think.log"

echo "[orch] 3/4 finetuned step-5828, thinking-ON (~2-5 h) ..."
"$PY" gpqa_run.py --items "$ITEMS" --checkpoint "$FT" --tokenizer "$BASE" \
  --thinking-on --max-new-tokens 8192 --batch-size 4 --gpus "$NGPU" \
  --out "$OUTDIR/gpqa_ft_think.jsonl" 2>&1 | tee "$OUTDIR/run_ft_think.log"

echo "[orch] 4/4 paired summary (thinking-ON) ..."
"$PY" gpqa_run.py --compare "$OUTDIR/gpqa_base_think.jsonl" "$OUTDIR/gpqa_ft_think.jsonl" \
  2>&1 | tee "$OUTDIR/paired_summary_thinking.txt"

echo "[orch] DONE -- morning: paired_summary_thinking.txt + dose_1ep_vs_base.txt"
echo "[orch] NOTE: if thinking-ON numbers look odd, spot-check with rescore_gpqa.py --"
echo "[orch]       long reasoning traces can hide new extraction shapes."