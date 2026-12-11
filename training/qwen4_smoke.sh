#!/usr/bin/env bash
# Qwen4-35B-A3B ActGRA SFT smoke test.
#
# REQUIRES all three GPUs free (~106 GiB of weights + ActGRA state).
# That means llama-server (the Hermes backend) must be STOPPED first —
# this session will be silent while the run holds the GPUs.
#
# Run:  bash qwen4_smoke.sh
# Log:  runs/arete-qwen4-smoke/console.log (also printed to stdout)
set -euo pipefail
cd /home/user/pocketrl
export CUDA_VISIBLE_DEVICES=0,1,2
# reduce allocator fragmentation (the OOM traceback itself suggested this)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# phase 0: converted text-only checkpoint (idempotent — skips if CONVERT_DONE exists)
/home/user/anaconda3/envs/pocketrl/bin/python /home/user/pocketrl/convert_qwen4_text.py \
  --src /home/user/.cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B/snapshots/849378c8db0d4537b7c6731738147378729d8920 \
  --out /home/user/models/qwen4-35b-text

# sanity: refuse to start if a GPU is still heavily occupied
/home/user/anaconda3/envs/pocketrl/bin/python - <<'EOF'
import torch
for i in range(torch.cuda.device_count()):
    free, total = torch.cuda.mem_get_info(i)
    status = "OK" if free > 40 * 2**30 else "OCCUPIED"
    print(f"gpu{i} {torch.cuda.get_device_name(i)}: {free/2**30:.1f}/{total/2**30:.1f} GiB free  [{status}]")
    if free <= 40 * 2**30:
        raise SystemExit("a GPU is still occupied — stop llama-server (and anything else on the GPUs) first")
EOF

mkdir -p runs/arete-qwen4-smoke
/home/user/anaconda3/envs/pocketrl/bin/python arete_sft.py \
  --model /home/user/models/qwen4-35b-text \
  --data /home/user/.cache/huggingface/hub/datasets--NousResearch--arete-data-pairs/snapshots/664cc9b71679199b76c49b8069eaed23bd618f80 \
  --min-accuracy 4 --max-rows 64 --steps 6 --grad-accum 1 --max-seq-len 1024 \
  --output runs/arete-qwen4-smoke \
  --gpus 3 --rank 128 --refresh 6 --min-sketch-tokens 2048 --lr 1e-6 --save-every 6 \
  --exclude '\.mlp\.experts\.' '\.mlp\.gate\.weight$' 'ngram_embedding\.weight' 'ple\.conv1d\.weight' 'hyper_connection_mixer\.input_mix_weight' '\.indexer\.' \
  2>&1 | tee runs/arete-qwen4-smoke/console.log
