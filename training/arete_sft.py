"""Arete-style values SFT on top of PocketRL's ActGRA memory core.

Teacher-forced supervised fine-tuning on prompt -> teacher-answer pairs (e.g.
NousResearch/arete-data-pairs), trained with ActGRA projected gradients and
rounding-remainder BF16 weights instead of dense FP32 optimizer state. No
rollouts, no rewards -- this is the "teach" half of the pipeline; the RLVR
half stays in pocketrl's own trainer.

Models whose text tower is rooted at `model.layers.*` with `model.embed_tokens`
and `lm_head` (Qwen2 / Qwen2.5 / Qwen3 / the converted Qwen4 text checkpoint).

Examples
--------
# mechanism smoke on a cached dense model, one GPU
python arete_sft.py --model Qwen/Qwen2.5-1.5B --data <arete-snapshot-dir> \
    --max-rows 128 --steps 6 --grad-accum 2 --max-seq-len 2048 \
    --output runs/arete-smoke --rank 32 --refresh 4 --lr 1e-4 --save-every 3

# Qwen4-35B-A3B (converted text-only dir) across three GPUs, experts frozen
python arete_sft.py --model /path/to/qwen4-35b-text --data <arete-snapshot-dir> \
    --gpus 3 --rank 128 --refresh 8 --lr 1e-5 --max-seq-len 4096 \
    --exclude '\.mlp\.experts\.' '\.mlp\.gate\.weight$' 'ple_embedding\.ngram_embedding' \
              'hyper_connection_mixer\.input_mix_weight' \
    --output runs/arete-qwen4 --steps 200
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="HF repo id or local checkpoint dir")
    p.add_argument("--data", required=True, help="arete-data-pairs snapshot dir (or HF dataset id)")
    p.add_argument("--subset", default="paired", help="dataset subset name")
    p.add_argument("--output", required=True, help="run directory")
    p.add_argument("--method", choices=("actgra", "dense"), default="actgra")
    # data shaping
    p.add_argument("--max-rows", type=int, default=0, help="cap on training rows (0 = all accepted)")
    p.add_argument("--min-accuracy", type=int, default=0, help="require review_scores.accuracy >= N (0 = no filter)")
    p.add_argument("--max-seq-len", type=int, default=4096, help="prompt+completion token cap")
    p.add_argument("--min-completion", type=int, default=8, help="drop rows whose completion is shorter")
    # optimization
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--rank", type=int, default=128)
    p.add_argument("--refresh", type=int, default=8, help="refit ActGRA bases every N steps")
    p.add_argument("--min-sketch-tokens", type=int, default=1024)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--remainder-bits", type=int, choices=(4, 8), default=4)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save-every", type=int, default=0, help="checkpoint every N steps (0 = only final)")
    p.add_argument("--resume", action="store_true")
    # hardware
    p.add_argument("--gpus", type=int, default=1)
    p.add_argument("--explicit-device-map", action="store_true",
                   help="hand-build the device_map: layers round-robin across every GPU, PLE n-gram table pinned to cpu. Bypasses device_map='auto', whose first-gpu reservation starves cuda:0 (gpu0 sat empty for a dozen runs).")
    p.add_argument("--gpu-margin-gib", type=float, default=12.0, help="per-GPU reservation (max_memory = total - this); keeps the model within GPU+CPU so nothing spills to disk/meta, while leaving activation headroom on each card")
    p.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True,
                   help="recompute activations in backward instead of storing them; required to fit long sequences on 48 GiB cards. Always use_reentrant=False so ActGRA's hooks stay compatible. (--no-gradient-checkpointing to disable)")
    p.add_argument("--exclude", nargs="*", default=(), help="regex patterns of parameter names to freeze")
    return p.parse_args()


def _tok_ids(result):
    """Normalize apply_chat_template(tokenize=True) output to a flat list of token ids.

    Some tokenizer backends (e.g. the Qwen4 TokenizersBackend) return a BatchEncoding
    with input_ids/attention_mask rather than a plain list; len() and slicing then
    operate on the wrong thing. Unwrap to the id list either way.
    """
    if hasattr(result, "input_ids"):
        val = result.input_ids
    else:
        val = result
    # single-example BatchEncoding wraps ids in an extra leading list
    if val and isinstance(val[0], list):
        val = val[0]
    return list(val)


def load_rows(args, tokenizer) -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset(args.data, name=args.subset, split="train")
    print(f"[data] subset '{args.subset}': {len(ds)} rows", flush=True)

    def keep(row):
        if not row.get("in_sft_accepted"):
            return False
        if args.min_accuracy:
            scores = (row.get("teacher_filter") or {}).get("review_scores") or {}
            acc = scores.get("accuracy")
            if acc is None or acc < args.min_accuracy:
                return False
        return True

    ds = ds.filter(keep)
    print(f"[data] after accepted/accuracy filter: {len(ds)} rows", flush=True)
    if args.max_rows:
        ds = ds.select(range(min(args.max_rows, len(ds))))

    eos = tokenizer.eos_token_id
    rows, skipped_long, skipped_short, skipped_mismatch = [], 0, 0, 0
    for row in ds:
        prompt = row["prompt"]
        response = ((row.get("teacher") or {}).get("response") or "").strip()
        if not response:
            continue
        prompt_ids = _tok_ids(tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=True
        ))
        full_ids = _tok_ids(tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}, {"role": "assistant", "content": response}],
            add_generation_prompt=False, tokenize=True,
        ))
        if full_ids[: len(prompt_ids)] != prompt_ids:
            # template boundaries are not prefix-stable for this row; rebuild by string
            joined = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}, {"role": "assistant", "content": response}],
                add_generation_prompt=False, tokenize=False,
            )
            prompt_only = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=False,
            )
            if not joined.startswith(prompt_only):
                skipped_mismatch += 1
                continue
            full_ids = tokenizer(joined, add_special_tokens=False)["input_ids"]
            prompt_ids = tokenizer(prompt_only, add_special_tokens=False)["input_ids"]
        n_prompt = len(prompt_ids)
        if len(full_ids) > args.max_seq_len:
            full_ids = full_ids[: args.max_seq_len]  # truncate the completion tail
        completion = full_ids[n_prompt:]
        if len(completion) < args.min_completion:
            skipped_short += 1
            continue
        if eos is not None and completion[-1] != eos:
            completion = completion + [eos]
            full_ids = full_ids + [eos]
        rows.append({
            "input_ids": full_ids,
            "labels": [-100] * n_prompt + list(completion),
            "n_completion": len(completion),
            "id": row.get("id", ""),
        })
    print(
        f"[data] built {len(rows)} rows "
        f"(skipped: {skipped_short} short, {skipped_mismatch} template-mismatch)", flush=True
    )
    if not rows:
        raise SystemExit("no usable rows")
    return rows


def build_explicit_device_map(model_path: str, num_gpus: int) -> dict:
    """Hand-built device_map, used instead of device_map='auto'.

    Why: 'auto' runs infer_auto_device_map, which reserves the biggest un-splittable layer
    (Qwen4's PLE-bearing decoder layer, ~39 GiB) on the FIRST gpu as cpu-offload headroom.
    That reservation exceeds any sane per-card budget, so cuda:0's usable capacity goes
    negative and the auto-placer silently walks past it -- gpu0 sat empty for a dozen runs.
    An explicit map has no such reservation: every card takes its share.

    Layout: embed_tokens / hyper_connection_mixer / lm_head on cuda:0; decoder layers
    round-robin across all visible GPUs; the 38 GiB PLE n-gram table pinned to host RAM.
    The PLE entry is deliberately MORE specific than its layer's entry ("model.layers.1"
    -> cuda:N, "model.layers.1.ple.ple_embedding.ngram_embedding" -> cpu) so the table
    resolves to cpu by longest-prefix match and loads to host RAM -- never spiking a card.
    Module paths come from the checkpoint's own safetensors index, not hardcoded, so a
    re-convert or a different checkpoint still lands correctly.

    KNOWN LIMITATION -- why --explicit-device-map is NOT wired into qwen4_smoke.sh:
    the PLE table lives inside decoder layer 1, and the round-robin "model.layers.1" ->
    cuda:N key below makes that layer a monolithic GPU block. accelerate's init_hook
    (hooks.py:299, place_submodules=True) then recursively moves every tensor under
    layers.1 -- the 38 GiB n-gram table included -- onto the card during dispatch, before
    the nested "…ngram_embedding -> cpu" entry is ever attached -> load-time OOM. "auto"
    dodges this only because its no-placement escape means layers.1 is never a single GPU
    key. Finishing this needs layers.1 keyed at its CHILDREN only (ple.ple_embedding ->
    cpu; attn_hyper_connection / linear_attn / mlp / mlp_hyper_connection / ple.{conv1d,
    key_proj,value_proj,norm_*} -> cuda:N) AND reworking how the table reaches cpu, because
    a cpu device_map entry engages accelerate's offload machinery (weights_map + meta +
    pre_forward re-materialize), which is a different contract than the .data.cpu() offload
    loop and NGramEmbedding.forward's weight.device read. Parked deliberately, not broken.
    """
    import glob
    import json
    import os

    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(model_path)
    text_config = config.get_text_config() if hasattr(config, "get_text_config") else config
    num_layers = text_config.num_hidden_layers

    device_map = {
        "model.embed_tokens": "cuda:0",
        "model.hyper_connection_mixer": "cuda:0",  # top-level; easy to orphan by guessing
        "lm_head": "cuda:0",
    }
    for i in range(num_layers):
        device_map[f"model.layers.{i}"] = f"cuda:{i % num_gpus}"

    index_files = glob.glob(os.path.join(model_path, "*.index.json"))
    if index_files:
        with open(index_files[0], encoding="utf-8") as fh:
            weight_map = json.load(fh)["weight_map"]
        for tensor_name in weight_map:
            if "ngram_embedding" in tensor_name:
                device_map[tensor_name.rsplit(".", 1)[0]] = "cpu"
    return device_map


def build_model(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    try:  # eager import; the lazy path masks qwen4_moe kernel-hub errors
        import transformers.models.qwen4_moe.modeling_qwen4_moe  # noqa: F401
    except Exception:
        pass
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    device_map = None
    max_memory = None
    if getattr(args, "explicit_device_map", False):
        device_map = build_explicit_device_map(args.model, args.gpus)
        n_cpu = sum(1 for v in device_map.values() if v == "cpu")
        print(f"[placement] explicit device_map: {len(device_map)} entries, {n_cpu} pinned to cpu", flush=True)
    elif args.gpus > 1 or torch.cuda.is_available():
        if args.gpus > 1:
            max_memory = {}
            for i in range(args.gpus):
                free, total = torch.cuda.mem_get_info(i)
                # Cap by TOTAL capacity minus a fixed reservation, not the instantaneous
                # free reading: a display-attached GPU's free VRAM fluctuates with desktop
                # composition, so `free - margin` over-trusts exactly the card that can't be
                # trusted and packs it past what forward activations need. min(free, cap)
                # still backs off for a genuinely busy card.
                cap = total - int(args.gpu_margin_gib * 2**30)
                # Integer device keys are REQUIRED by this accelerate build's get_max_memory
                # (string "cuda:0" raises ValueError). The cuda:0 skip seen with these int keys
                # is therefore NOT a key-format issue -- investigating placement logic directly.
                max_memory[i] = max(int(min(free, cap)), 1 << 30)
            device_map = "auto"
        else:
            device_map = {"": "cuda:0" if torch.cuda.is_available() else "cpu"}
    # use_kernels=False: transformers 5.26's kernelize() sets _kernels_device from
    # device_map.values(), which -- once max_memory forces a resolved map -- are bare int
    # device indices; get_device_type(int) then raises ('int' object has no attribute 'type').
    # Qwen4's causal_conv1d already falls back to reference (the package isn't installed), so
    # hub kernels buy little here; skipping kernelization sidesteps the crash, correctness intact.
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map=device_map, attn_implementation="sdpa",
        max_memory=max_memory, use_kernels=False,
    )
    model.config.use_cache = False
    model.requires_grad_(False)
    # train(), not eval(): GradientCheckpointingLayer only activates when self.training is
    # True (modeling_layers.py:96 `if self.gradient_checkpointing and self.training and
    # torch.is_grad_enabled()`). In eval() the flag was set but every layer skipped it --
    # identical step times, no memory freed, OOM at step 6. Safe here: attention_dropout=0.0
    # and no batchnorm, so for this model train() and eval() differ only in checkpointing.
    model.train()

    # Qwen4's PLE n-gram table (~38 GiB bf16) is a lookup, not compute. accelerate's
    # _no_placement_params escape only fires when the containing decoder layer does NOT
    # fit on the next device; on 48 GiB cards it fits (~40 GiB <= budget), so the table
    # lands on a GPU and crowds out the core weights -> OOM in the first forward. Force
    # it to host RAM unconditionally.
    #
    # For the lookup to actually run on CPU, TWO device decisions must agree:
    #   1. the weight device (below). transformers' NGramEmbedding.forward reads
    #      weight.device as its local execution_device and sends ngram_ids there;
    #   2. accelerate's AlignDevicesHook on this module. device_map="auto" left its
    #      hook.execution_device at cuda:0, and pre_forward() does
    #      send_to_device(args, hook.execution_device) -- shoving ngram_ids back to the
    #      GPU *after* (1) put them on cpu -> "Expected all tensors on the same device
    #      (cpu and cuda:0)" inside F.embedding. The hook has offload=False (the table was
    #      placed on a GPU, not offloaded), so it never moves the weight back; retargeting
    #      execution_device to cpu keeps index and weight together. Only the small gathered
    #      result crosses PCIe, via NGramEmbedding's .to(ngram_ids.device).
    # The table is frozen (excluded from ActGRA), so no gradients are touched.
    from torch import nn
    for name, module in model.named_modules():
        if isinstance(module, nn.Embedding) and module.weight.numel() >= 1_000_000_000:
            before = module.weight.device
            module.weight.data = module.weight.data.cpu()
            hook = getattr(module, "_hf_hook", None)
            retargeted = False
            if hook is not None and hasattr(hook, "execution_device"):
                hook.execution_device = torch.device("cpu")
                retargeted = True
            print(f"[memory] PLE n-gram table {module.weight.numel()/1e9:.1f}B elems: "
                  f"{before} -> cpu" + (", hook -> cpu" if retargeted else ", (no align hook)"),
                  flush=True)
    # Activation memory is the binding constraint on these 48 GiB cards at max sequence
    # length: the MoE backward's dense grad_weight spike (a 512 MiB zeros_like for the
    # *frozen* experts) OOM'd the tightest card at step 6. Checkpointing recomputes
    # activations during backward instead of storing them, freeing several GiB -- and the
    # real 4096-token runs need it regardless. use_reentrant=False is mandatory: reentrant
    # mode runs the forward under no_grad, so ActGRA's projection hooks would hit outputs
    # that don't require grad and crash on register_hook. Under False the projection hook can
    # re-fire during recompute, but the recomputed tensor receives no gradient, so captures stay
    # baseline-identical (verified on CPU against the real GradientCheckpointingLayer path).
    if args.gradient_checkpointing:
        model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
        print("[memory] activation checkpointing enabled (use_reentrant=False)", flush=True)
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            free, total = torch.cuda.mem_get_info(i)
            print(f"[memory] gpu{i}: {free/2**30:.1f}/{total/2**30:.1f} GiB free after PLE offload",
                  flush=True)
    return model, tokenizer


def build_optimizer(args, model):
    if args.method == "dense":
        from pocketrl.methods import Dense

        return Dense(model, lr=args.lr, max_grad_norm=args.max_grad_norm)
    from pocketrl.actgra import ActGRA

    # Qwen4's PLE injects hashed n-gram features through its own embedding path
    # (ngram_embedding -> key_proj/value_proj) that the embed_tokens anchor never touches,
    # so those Linears' outputs never require grad and step() aborts on a missing gradient.
    # Anchor each ple_embedding module; the table stays frozen on host RAM and the detached
    # anchor keeps backward from routing into the cpu lookup.
    ple_anchors = tuple(
        module for name, module in model.named_modules() if name.endswith(".ple_embedding")
    )
    print(f"[actgra] anchored {len(ple_anchors)} PLE n-gram path(s) for gradient flow", flush=True)
    return ActGRA(
        model, rank=args.rank, refresh=args.refresh, min_sketch_tokens=args.min_sketch_tokens,
        lr=args.lr, remainder_bits=args.remainder_bits, max_grad_norm=args.max_grad_norm,
        seed=args.seed, exclude=tuple(args.exclude), extra_anchors=ple_anchors,
    )


def save_run(root: Path, model, optimizer, args, step: int, metrics: dict):
    out = root / f"step-{step:06d}"
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out, safe_serialization=True)
    torch.save(optimizer.state_dict(), out / "optimizer.pt")
    (out / "run.json").write_text(json.dumps({"args": vars(args), "step": step, "metrics": metrics}, indent=2))
    (root / "latest.json").write_text(json.dumps({"step": step}))
    print(f"[save] {out}", flush=True)


def main() -> None:
    args = parse_args()
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    log_path = root / "metrics.jsonl"

    model, tokenizer = build_model(args)
    first_device = next(model.parameters()).device
    print(f"[model] loaded on {first_device} ({sum(p.numel() for p in model.parameters())/1e9:.1f}B params)", flush=True)
    # Diagnostic: actual per-device placement after load + PLE offload. Answers, in one
    # glance, whether device_map="auto" gave cuda:0 anything, how the body spread across
    # the cards, and whether anything fell to meta (disk offload) that ActGRA would choke on.
    from collections import Counter, defaultdict
    _dev_params = defaultdict(int)
    _dev_tensors = Counter()
    for _p in model.parameters():
        _dev_params[str(_p.device)] += _p.numel()
        _dev_tensors[str(_p.device)] += 1
    for _dev in sorted(_dev_params, key=lambda d: -_dev_params[d]):
        print(f"[device-map] {_dev}: {_dev_params[_dev]/1e9:.2f}B params / {_dev_tensors[_dev]} tensors", flush=True)
    rows = load_rows(args, tokenizer)

    optimizer = build_optimizer(args, model)
    if args.method == "actgra":
        n_proj = sum(1 for _ in optimizer._layers)
        proj_params = sum(m.weight.numel() for _, m in ((n, l.module) for n, l in optimizer._layers.items()))
        print(f"[actgra] projecting {n_proj} Linears ({proj_params/1e9:.2f}B), {len(optimizer._small)} small params", flush=True)

    start_step = 0
    if args.resume:
        latest = root / "latest.json"
        if latest.is_file():
            start_step = json.loads(latest.read_text())["step"]
            ckpt = root / f"step-{start_step:06d}"
            optimizer.load_state_dict(torch.load(ckpt / "optimizer.pt", map_location="cpu", weights_only=True))
            print(f"[resume] from step {start_step}", flush=True)

    rng = random.Random(args.seed)
    order = rng.sample(range(len(rows)), len(rows))
    cursor = (start_step * args.grad_accum) % len(order)
    stream = (rows[order[(cursor + i) % len(order)]] for i in range(10**9))

    metrics_stream = log_path.open("a", encoding="utf-8", buffering=1)
    last_saved = start_step

    def log(metrics):
        line = json.dumps(metrics, allow_nan=False)
        print(line, flush=True)
        metrics_stream.write(line + "\n")

    for step in range(start_step + 1, args.steps + 1):
        t0 = time.monotonic()
        if hasattr(optimizer, "needs_refit") and optimizer.needs_refit:
            with optimizer.calibrate():
                tokens = 0
                for row in rows[:16]:
                    ids = torch.tensor([row["input_ids"]], device=first_device)
                    with torch.no_grad():
                        model(input_ids=ids, use_cache=False)
                    tokens += len(row["input_ids"])
                    if tokens >= args.min_sketch_tokens:
                        break
            print(f"[calibrate] refit bases on {tokens} tokens", flush=True)

        optimizer.begin_step()
        loss_sum, tokens_step, n_micro = 0.0, 0, 0
        for _ in range(args.grad_accum):
            row = next(stream)
            ids = torch.tensor([row["input_ids"]], device=first_device)
            labels = torch.tensor([row["labels"]], device=first_device)
            out = model(input_ids=ids, labels=labels, use_cache=False)
            (out.loss / args.grad_accum).backward()
            loss_sum += float(out.loss.detach())
            tokens_step += row["n_completion"]
            n_micro += 1
        norm = optimizer.step()
        seconds = time.monotonic() - t0
        log({
            "step": step, "loss": loss_sum / n_micro, "grad_norm": norm,
            "completion_tokens": tokens_step, "seconds": round(seconds, 2),
        })
        if args.save_every and (step % args.save_every == 0 or step == args.steps):
            save_run(root, model, optimizer, args, step, {"loss": loss_sum / n_micro, "grad_norm": norm})
            last_saved = step

    if args.steps != last_saved:
        save_run(root, model, optimizer, args, args.steps, {"final": True})
    metrics_stream.close()


if __name__ == "__main__":
    sys.exit(main())
