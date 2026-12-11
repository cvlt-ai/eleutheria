#!/usr/bin/env python
"""Vision-grounding probe: does the arete-finetuned body still accept restored
vision weights?

Loads a vision-capable checkpoint with Qwen4MoeForConditionalGeneration, runs
the synthetic probes (vision_probe/probes.jsonl), and scores responses against
ground truth. --checkpoint can point at the original multimodal cache dir for a
paired read (run separately; ~2x total time).

--dry-run exercises the processor + template + image preprocessing on CPU
without loading the model.
"""
import argparse
import json
import re
import time
from pathlib import Path

import torch

PROBE_DIR = Path("/home/user/pocketrl/vision_probe")
RESTORED = Path("/home/user/models/qwen4-35b-arete-vision")
TXT = Path("/home/user/models/qwen4-35b-text")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default=str(RESTORED))
    p.add_argument("--out", default=str(PROBE_DIR / "probe_results.jsonl"))
    p.add_argument("--gpus", type=int, default=3)
    p.add_argument("--gpu-margin-gib", type=float, default=12.0)
    p.add_argument("--max-new-tokens", type=int, default=96)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def score(response, probe):
    r = (response or "").strip()
    if not r:
        return False
    m = probe.get("match")
    gts = probe.get("ground_truth") or []
    if m == "all_substrings":
        return all(g in r for g in gts)
    if m == "casefold_substring":
        rc = r.casefold()
        return all(g.casefold() in rc for g in gts)
    if m == "number_in_range":
        lo, hi = probe["expect_num_range"]
        return any(lo <= float(n) <= hi for n in re.findall(r"-?\d+(?:\.\d+)?", r))
    return False


def build_inputs(probe, processor):
    """The processor's designed path: apply_chat_template(tokenize=True,
    return_dict=True) collects visuals from the conversation, expands each
    vision pad to its real token count, and returns the full BatchFeature
    (pixel_values, *_grid_thw, mm_token_type_ids, ...) in one call."""
    from PIL import Image
    img = Image.open(probe["image"]).convert("RGB")
    conv = [{"role": "user", "content": [
        {"type": "image", "image": img},
        {"type": "text", "text": probe["question"]},
    ]}]
    return processor.apply_chat_template(
        conv, add_generation_prompt=True, tokenize=True, return_dict=True,
        return_tensors="pt", enable_thinking=False)


def load_model(args):
    import transformers.models.qwen4_moe.modeling_qwen4_moe  # noqa: F401  (register)
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForConditionalGeneration
    from transformers import AutoProcessor

    # Pre-flight key check: the exact failure mode seen 2026-12-09 (flat text
    # layout loaded into the nested multimodal class) initializes a RANDOM body
    # and produces gibberish that looks like model output. A few seconds on
    # meta device; raise on ANY expected key the checkpoint cannot supply.
    from accelerate import init_empty_weights
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(args.checkpoint)
    with init_empty_weights():
        ref = Qwen4MoeForConditionalGeneration(cfg)
    expected = {n for n, _ in ref.named_parameters()}
    idx_path = Path(args.checkpoint) / "model.safetensors.index.json"
    have = set(json.load(open(idx_path))["weight_map"]) if idx_path.exists() else set()
    missing = sorted(expected - have)
    unexpected = sorted(have - expected)
    print(f"[probe] key check: expected {len(expected)} | have {len(have)} | "
          f"missing {len(missing)} | unexpected {len(unexpected)}")
    if unexpected:
        print(f"[probe]   unexpected sample (buffers/tied, informational): {unexpected[:3]}")
    # Converter-aware: transformers registers a shard-concat WeightConverter for
    # the Qwen4 PLE n-gram table (alias qwen4_moe_text -> qwen4_exp_text; source
    # "ngram_embedding.shard_*.weight" -> Concatenate(dim=0, num_shards=
    # split_ngram_parts)). The ORIGINAL release ships the table as 128 shard
    # keys with no merged key, and state-dict assembly reads file keys() -- not
    # the index -- so the shards flow in and the converter assembles the table.
    # A "missing" PLE key alongside shard keys is therefore EXPECTED. (Adding a
    # merged key next to the shards collides with the converter's target --
    # verified 2026-12-09: [10000224,128] ghost mismatch. Load the release as
    # shipped.)
    ple = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight"
    n_shards = sum(1 for k in have if "ngram_embedding.shard_" in k)
    if ple in missing and n_shards:
        missing = [k for k in missing if k != ple]
        print(f"[probe]   PLE key supplied by the shard-concat converter ({n_shards} shards) -- OK")
    if missing:
        raise SystemExit(
            f"[probe] KEY MISMATCH: {len(missing)} expected keys absent from the "
            f"checkpoint (first: {missing[:3]}) -- the body would load RANDOM. "
            "Fix the layout before running.")

    max_memory = {}
    for i in range(args.gpus):
        free, total = torch.cuda.mem_get_info(i)
        cap = total - int(args.gpu_margin_gib * 2 ** 30)
        max_memory[i] = max(int(min(free, cap)), 1 << 30)
    model = Qwen4MoeForConditionalGeneration.from_pretrained(
        args.checkpoint, dtype=torch.bfloat16, device_map="auto",
        attn_implementation="sdpa", max_memory=max_memory, use_kernels=False)
    meta = [n for n, p in model.named_parameters() if p.is_meta]
    if meta:
        raise RuntimeError(
            f"{len(meta)} parameter(s) on the meta device -- accelerate disk-offloaded "
            f"them; the memory plan did not fit (first: {meta[0]})")
    model.config.use_cache = True
    model.eval()
    model.requires_grad_(False)
    from torch import nn
    for name, module in model.named_modules():
        if isinstance(module, nn.Embedding) and module.weight.numel() >= 1_000_000_000:
            module.weight.data = module.weight.data.cpu()
            hook = getattr(module, "_hf_hook", None)
            if hook is not None and hasattr(hook, "execution_device"):
                hook.execution_device = torch.device("cpu")
            print(f"[probe] PLE table -> cpu ({name})", flush=True)
    processor = AutoProcessor.from_pretrained(args.checkpoint, trust_remote_code=True)
    return model, processor


def main():
    args = parse_args()
    probes = [json.loads(l) for l in (PROBE_DIR / "probes.jsonl").open()]
    if args.limit:
        probes = probes[: args.limit]

    if args.dry_run:
        from transformers import AutoProcessor
        from PIL import Image
        proc = AutoProcessor.from_pretrained(args.checkpoint, trust_remote_code=True)
        pr = probes[0]
        img = Image.open(pr["image"]).convert("RGB")
        conv = [{"role": "user", "content": [
            {"type": "image", "image": img},
            {"type": "text", "text": pr["question"]},
        ]}]
        text = proc.apply_chat_template(conv, add_generation_prompt=True,
                                        tokenize=False, enable_thinking=False)
        print("[dry-run] rendered head:", text[:240].replace("\n", " "))
        batch = proc.apply_chat_template(conv, add_generation_prompt=True,
                                         tokenize=True, return_dict=True,
                                         return_tensors="pt", enable_thinking=False)
        print("[dry-run] batch keys:")
        for k, v in batch.items():
            try:
                print(f"  {k}: {tuple(v.shape)} {v.dtype}")
            except AttributeError:
                print(f"  {k}: {type(v).__name__}")
        if "pixel_values" not in batch:
            raise SystemExit("DRY-RUN FAIL: no pixel_values in batch")
        print("[dry-run] OK -- CPU path verified")
        return

    model, proc = load_model(args)
    in_dev = model.get_input_embeddings().weight.device
    outp = Path(args.out)
    results = []
    t0 = time.time()
    with torch.no_grad():
        for pr in probes:
            batch = build_inputs(pr, proc)
            batch = {k: (v.to(in_dev) if hasattr(v, "to") else v) for k, v in batch.items()}
            plen = batch["input_ids"].shape[1]
            gen = model.generate(**batch, max_new_tokens=args.max_new_tokens, do_sample=False)
            text = proc.tokenizer.decode(gen[0, plen:], skip_special_tokens=True).strip()
            passed = score(text, pr)
            results.append({"id": pr["id"], "question": pr["question"], "response": text,
                            "ground_truth": pr.get("ground_truth"),
                            "expect_num_range": pr.get("expect_num_range"),
                            "pass": passed})
            print(f"[probe] {pr['id']}: {'PASS' if passed else 'FAIL'} | {text[:90]!r}", flush=True)
    npass = sum(1 for r in results if r["pass"])
    print(f"\n[probe] {npass}/{len(results)} passed | {time.time() - t0:.0f}s")
    with outp.open("w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    print(f"[probe] results -> {outp}")


if __name__ == "__main__":
    main()