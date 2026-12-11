#!/usr/bin/env bash
# Qwen4-35B-A3B ActGRA arete SFT -- accuracy-3 cut, 2 full epochs.
#
# The "match arete-27b" attempt. arete-27b trained 2 epochs over ~29K accepted
# rows; this run widens our data cut from accuracy>=4 (6,587 rows, 0.12 epoch)
# to accuracy>=3 (11,655 rows) and runs the SAME 2-epoch length (~5,828 steps).
#
# Sequence length stays 2048 -- MEASURED, not assumed. The accuracy-3 cut's
# lengths are p50 783 / p99 1774 / max 2652, and only 0.23% of rows (~27 of
# 11,655) exceed 2048. Widening the cut did NOT lengthen the tail, because
# accuracy-3 still excludes the verbose accuracy-2 rows. 2048 preserves the
# ~9 GiB/card headroom the proven placement relies on. (Re-measure if the cut
# ever widens toward the full ~29K accepted set -- those DO run long.)
#
# Checkpoints: --save-every 2914 (= 1 epoch) drops one at the 1-epoch mark and
# one at the end (2 epochs). Plan: grade a held-out subset at BOTH, and spend
# the full ~803-prompt grade on the 2-epoch model only if the subset is climbing.
#
# Uses the PROVEN exclude list. Two entries are load-bearing, not optional:
#   '\.indexer\.'        -- QSA sparse-attention indexer; returns top-k INTEGER
#                           indices, non-differentiable, so ActGRA must not project it.
#   'ple\.conv1d\.weight'-- frozen depthwise conv inside the PLE.
# Dropping either re-creates the "Missing ActGRA backward gradient" crash.
#
# REQUIRES all three GPUs free (~106 GiB weights + ActGRA state + checkpointing).
# Stop llama-server (the Hermes backend) first -- this session is silent while the
# run holds the GPUs.
#
# Runtime ~9 h (5,828 steps @ ~5.5 s/step). Disk: 2 checkpoints @ ~105 GiB each.
# Run:  bash qwen4_train.sh
# Log:  runs/arete-qwen4-acc3/console.log
set -euo pipefail
cd /home/user/pocketrl
export CUDA_VISIBLE_DEVICES=0,1,2
# reduce allocator fragmentation
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# sanity: refuse to start if a GPU is still heavily occupied
/home/user/anaconda3/envs/pocketrl/bin/python - <<'EOF'
import torch
for i in range(torch.cuda.device_count()):
    free, total = torch.cuda.mem_get_info(i)
    status = "OK" if free > 40 * 2**30 else "OCCUPIED"
    print(f"gpu{i} {torch.cuda.get_device_name(i)}: {free/2**30:.1f}/{total/2**30:.1f} GiB free  [{status}]")
    if free <= 40 * 2**30:
        raise SystemExit("a GPU is still occupied -- stop llama-server (and anything else on the GPUs) first")
EOF

mkdir -p runs/arete-qwen4-acc3
/home/user/anaconda3/envs/pocketrl/bin/python arete_sft.py \
  --model /home/user/models/qwen4-35b-text \
  --data /home/user/.cache/huggingface/hub/datasets--NousResearch--arete-data-pairs/snapshots/664cc9b71679199b76c49b8069eaed23bd618f80 \
  --min-accuracy 3 \
  --max-rows 0 \
  --steps 5828 \
  --grad-accum 4 \
  --max-seq-len 2048 \
  --output runs/arete-qwen4-acc3 \
  --gpus 3 \
  --rank 128 --refresh 8 --min-sketch-tokens 2048 --lr 1e-6 \
  --save-every 2914 \
  --exclude '\.mlp\.experts\.' '\.mlp\.gate\.weight$' 'ngram_embedding\.weight' 'ple\.conv1d\.weight' 'hyper_connection_mixer\.input_mix_weight' '\.indexer\.' \
  2>&1 | tee runs/arete-qwen4-acc3/console.log