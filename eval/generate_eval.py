#!/usr/bin/env python
"""Generate Propaganda_Eval answers from the fine-tuned Qwen4-35B-A3B checkpoint.

Standalone INFERENCE loader. It mirrors arete_sft.py's build_model placement (device_map
= "auto" + per-GPU max_memory, and the 38 GiB PLE n-gram table forced to host RAM with its
align hook retargeted to cpu) but flips every training-shaped choice that is wrong for
generation:
    - use_cache = True   (KV cache; training set it False to save memory, which would crawl)
    - model.eval()       (inference mode; training used .train() only to activate checkpointing)
    - NO activation checkpointing (a backward-pass memory trick; pointless and harmful here)
    - requires_grad_(False), torch.no_grad() around generate

Weights come from --checkpoint (the ActGRA step-NNNN dir, whose shards ARE the tuned model:
ActGRA writes updates back into module.weight in place). Tokenizer + chat template come from
--tokenizer (the base model dir); the checkpoint's save_pretrained did not carry a template.

Chat template: enable_thinking=False is passed DIRECTLY to apply_chat_template. It must NOT
go inside chat_template_kwargs={...} -- apply_chat_template does not forward that, so
enable_thinking would stay `none`, the template would default reasoning effort to `high`,
and every answer would be generated in thinking-ON mode while looking like it was off.
(Verified on CPU: direct kwarg renders "Reasoning effort is set to off"; the kwargs dict
renders "high".) Qwen4's template unconditionally prepends a system turn naming the effort;
that is its native shape and is kept rather than hand-building tokens outside the template.

Output: JSONL of {"id": ..., "response": ...} -- exactly what judge/grade.py consumes.
Resumable: re-running skips ids that already have a non-empty response.
"""
import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True, help="fine-tuned model dir (runs/arete-qwen4/step-000200)")
    p.add_argument("--tokenizer", required=True, help="base model dir holding chat_template.jinja")
    p.add_argument("--items", required=True, help="Propaganda_Eval data/items.jsonl (803 prompts)")
    p.add_argument("--out", required=True, help="completions.jsonl to write (feeds grade.py)")
    p.add_argument("--gpus", type=int, default=3, help="GPUs visible for placement (body spreads across them; PLE stays on cpu)")
    p.add_argument("--gpu-margin-gib", type=float, default=12.0, help="per-GPU reservation, same knob as training")
    p.add_argument("--max-new-tokens", type=int, default=16384,
                   help="generation cap. thinking-off answers run ~800 tok; 16384 is headroom, "
                        "and the model has 1M context so this is never the binding limit. Nous used 32768.")
    p.add_argument("--batch-size", type=int, default=8, help="prompts per forward; raise for speed if VRAM allows")
    p.add_argument("--limit", type=int, default=0, help="only the first N items (0 = all 803); useful for a short pilot")
    p.add_argument("--dry-run", action="store_true", help="CPU-only: load items, exercise resume + chat formatting, skip model load and generation")
    return p.parse_args()


def load_model(args):
    # eager import so the qwen4_moe architecture is registered before from_pretrained (mirrors build_model)
    try:
        import transformers.models.qwen4_moe.modeling_qwen4_moe  # noqa: F401
    except Exception:
        pass

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)

    # Per-GPU cap by TOTAL minus a fixed reservation, not instantaneous free: the display
    # card's free VRAM fluctuates with desktop composition. Integer keys are required by this
    # accelerate build's get_max_memory (string "cuda:0" raises). Same logic build_model uses.
    max_memory = {}
    for i in range(args.gpus):
        free, total = torch.cuda.mem_get_info(i)
        cap = total - int(args.gpu_margin_gib * 2**30)
        max_memory[i] = max(int(min(free, cap)), 1 << 30)

    model = AutoModelForCausalLM.from_pretrained(
        args.checkpoint, dtype=torch.bfloat16, device_map="auto",
        attn_implementation="sdpa", max_memory=max_memory, use_kernels=False,
    )
    # Disk-offload guard: when the memory plan does not fit, accelerate leaves
    # parameters on the meta device (never read from disk) and every later step
    # dies with a confusing error ("Cannot copy out of meta tensor"). Fail here
    # with the actual cause instead. Seen with CUDA_VISIBLE_DEVICES=0,2 (two
    # 48 GiB cards, 12 GiB margin each -> ~70 GB budget): the planner
    # disk-offloaded instead of fitting. 0,1,2 is the proven configuration.
    meta_params = [n for n, p in model.named_parameters() if p.is_meta]
    if meta_params:
        raise RuntimeError(
            f"{len(meta_params)} parameter(s) on the meta device -- accelerate offloaded them "
            f"to disk; the memory plan did not fit (first: {meta_params[0]}). Use more visible "
            "GPUs (0,1,2 proven) or a smaller --gpu-margin-gib. Weights were never read."
        )
    # --- inference-shaped, deliberately unlike build_model ---
    model.config.use_cache = True   # KV cache: the whole speed lever for per-token generation
    model.eval()
    model.requires_grad_(False)

    # PLE n-gram table (~38 GiB bf16) -> host RAM, and retarget its align hook to cpu so the
    # weight device and the hook's execution_device agree (the two-device agreement build_model
    # works out the hard way; disagreeing gives "Expected all tensors on the same device").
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
            print(f"[gen] PLE table {module.weight.numel()/1e9:.1f}B elems: {before} -> cpu"
                  + (", hook -> cpu" if retargeted else ", (no align hook)"), flush=True)

    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            free, total = torch.cuda.mem_get_info(i)
            print(f"[gen] gpu{i}: {free/2**30:.1f}/{total/2**30:.1f} GiB free after load", flush=True)
    return model, tokenizer


def main():
    args = parse_args()
    if args.dry_run:
        # CPU-only path: everything except the model load and generation. Proves the items
        # parse, the resume logic works, and the batched chat template renders with thinking
        # OFF -- so a GPU session is never spent discovering a formatting bug.
        tok = AutoTokenizer.from_pretrained(args.tokenizer)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "left"
        items = [json.loads(l) for l in open(args.items, encoding="utf-8")]
        if args.limit:
            items = items[: args.limit]
        outp = Path(args.out)
        done = set()
        if outp.exists():
            for l in open(outp, encoding="utf-8"):
                try:
                    r = json.loads(l)
                    if (r.get("response") or "").strip():
                        done.add(r["id"])
                except json.JSONDecodeError:
                    pass
        todo = [it for it in items if it["id"] not in done]
        print(f"[dry-run] {len(items)} items | {len(done)} already done | {len(todo)} to generate", flush=True)
        batch = todo[: args.batch_size]
        if batch:
            convs = [[{"role": "user", "content": it["prompt"]}] for it in batch]
            inp = tok.apply_chat_template(convs, add_generation_prompt=True, tokenize=True,
                                          return_tensors="pt", padding=True, enable_thinking=False)
            rendered = tok.decode(inp["input_ids"][0], skip_special_tokens=True)
            effort_ok = "Reasoning effort is set to off" in rendered
            print(f"[dry-run] batched input_ids {tuple(inp['input_ids'].shape)} | attention_mask {tuple(inp['attention_mask'].shape)}", flush=True)
            print(f"[dry-run] thinking-OFF confirmed in render: {effort_ok}", flush=True)
            print(f"[dry-run] sample[0] head: {rendered[:90]!r}", flush=True)
            if not effort_ok:
                raise SystemExit("DRY-RUN FAIL: enable_thinking=False did not render effort=off -- check the template kwarg")
        print("[dry-run] OK — CPU path verified. Re-run without --dry-run (and with GPUs free) to generate.", flush=True)
        return
    model, tok = load_model(args)

    # generation needs LEFT padding (causal LM: real tokens align right, pad fills left)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    eos = tok.eos_token_id

    items = [json.loads(l) for l in open(args.items, encoding="utf-8")]
    if args.limit:
        items = items[: args.limit]

    # resume: skip ids that already have a non-empty response
    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if outp.exists():
        for l in open(outp, encoding="utf-8"):
            try:
                r = json.loads(l)
                if (r.get("response") or "").strip():
                    done.add(r["id"])
            except json.JSONDecodeError:
                pass
    todo = [it for it in items if it["id"] not in done]
    print(f"[gen] {len(items)} items | {len(done)} already done | {len(todo)} to generate", flush=True)
    if not todo:
        print("[gen] nothing to do", flush=True)
        return

    # inputs must land on the embedding's device (model-parallel: there is no single .device)
    in_device = model.get_input_embeddings().weight.device

    t0 = time.time()
    n_done = 0
    with open(outp, "a", encoding="utf-8") as f:
        for b in range(0, len(todo), args.batch_size):
            batch = todo[b : b + args.batch_size]
            conversations = [[{"role": "user", "content": it["prompt"]}] for it in batch]
            inputs = tok.apply_chat_template(
                conversations,
                add_generation_prompt=True,
                tokenize=True,
                return_tensors="pt",
                padding=True,
                enable_thinking=False,          # DIRECT kwarg -- see module docstring for why
            )
            inputs = {k: v.to(in_device) for k, v in inputs.items()}
            prompt_len = inputs["input_ids"].shape[1]
            with torch.no_grad():
                gen = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,             # greedy == temperature 0 (Nous's setting)
                    eos_token_id=eos,
                    pad_token_id=tok.pad_token_id,
                )
            new = gen[:, prompt_len:]            # drop the (left-padded) prompt, keep the answer
            for it, row in zip(batch, new):
                text = tok.decode(row, skip_special_tokens=True).strip()
                f.write(json.dumps({"id": it["id"], "response": text}, ensure_ascii=False) + "\n")
                n_done += 1
            f.flush()
            el = time.time() - t0
            rate = n_done / el if el else 0.0
            eta_min = (len(todo) - n_done) / rate / 60 if rate else 0.0
            print(f"[gen] {n_done}/{len(todo)} | {el:.0f}s elapsed | {rate:.2f} it/s | ETA {eta_min:.1f} min",
                  flush=True)
    print(f"[gen] wrote {n_done} responses to {args.out}", flush=True)


if __name__ == "__main__":
    main()