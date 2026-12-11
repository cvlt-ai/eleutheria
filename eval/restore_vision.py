#!/usr/bin/env python
"""Build a vision-restored copy of the arete-finetuned Qwen4-35B-A3B checkpoint.

The text-only conversion (convert_qwen4_text.py) dropped model.visual.* (333
tensors, ~0.83 GiB bf16) and mtp.* (31) for text-only training. This folds the
VISION half back in. The MTP head stays out on purpose: no transformers class
uses it, and it would be stale against the finetuned body anyway.

Output: /home/user/models/qwen4-35b-arete-vision/
  - finetuned shards (runs/arete-qwen4-acc3/step-005828) REWRITTEN with
    multimodal-layout keys: model.X -> model.language_model.X. The flat text
    layout (Qwen4MoeForCausalLM naming) loaded into
    Qwen4MoeForConditionalGeneration silently initializes a RANDOM body --
    verified 2026-12-09: 334/1308 tensors loaded, gibberish output.
  - model-visual.safetensors: the 333 model.visual.* tensors copied verbatim
    from the original Qwen4-35B-A3B in the local HF cache
  - config.json = the ORIGINAL multimodal config verbatim (model_type
    qwen4_moe + vision_config + image_token_id); the finetune never touched
    config, and no MTP class exists in transformers, so the absent mtp.*
    weights are moot
  - merged index (975 finetuned + 333 visual = 1308 tensors)
  - tokenizer/processor files symlinked from the text model dir
  - VISION_RESTORE_DONE marker

Nothing is modified in place; the finetuned checkpoint stays byte-identical.
"""
import json
import os
from collections import defaultdict
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

FIN = Path("/home/user/pocketrl/runs/arete-qwen4-acc3/step-005828")
TXT = Path("/home/user/models/qwen4-35b-text")
SNAP = Path("/home/user/.cache/huggingface/hub/"
            "models--Qwen--Qwen4-35B-A3B/snapshots/"
            "849378c8db0d4537b7c6731738147378729d8920")
OUT = Path("/home/user/models/qwen4-35b-arete-vision")


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    # 1. visual tensors from the original cache (one shard at a time)
    oidx = json.load(open(SNAP / "model.safetensors.index.json"))["weight_map"]
    vis = sorted(n for n in oidx if n.startswith("model.visual."))
    by_shard = defaultdict(list)
    for n in vis:
        by_shard[oidx[n]].append(n)
    visual = {}
    for shard, names in by_shard.items():
        part = load_file(str(SNAP / shard))
        for n in names:
            visual[n] = part[n]
        del part
    if len(visual) != 333:
        raise SystemExit(f"expected 333 visual tensors, got {len(visual)}")
    dts = {str(t.dtype) for t in visual.values()}
    if dts != {"torch.bfloat16"}:
        raise SystemExit(f"unexpected visual dtypes: {dts}")
    vpath = OUT / "model-visual.safetensors"
    save_file(visual, str(vpath), metadata={"format": "pt"})
    vbytes = sum(t.numel() * t.element_size() for t in visual.values())
    print(f"[restore] model-visual.safetensors: {len(visual)} tensors, {vbytes / 2**30:.2f} GiB")
    del visual

    # 2. finetuned shards, REWRITTEN with multimodal-layout keys:
    # the text checkpoint uses the flat Qwen4MoeForCausalLM layout
    # (model.layers.*), but Qwen4MoeForConditionalGeneration expects the
    # language body nested under model.language_model.* alongside
    # model.visual.*. Rename every model.X -> model.language_model.X
    # (except model.visual.* and lm_head.weight).
    fidx = json.load(open(FIN / "model.safetensors.index.json"))
    wmap_fin = fidx["weight_map"]

    def rename_key(k):
        if (k.startswith("model.visual.") or k == "lm_head.weight"
                or not k.startswith("model.")):
            return k
        return "model.language_model." + k[len("model."):]

    renamed_wmap = {}
    for s in sorted(set(wmap_fin.values())):
        tensors = load_file(str(FIN / s))
        out_tensors = {rename_key(k): v for k, v in tensors.items()}
        save_file(out_tensors, str(OUT / s), metadata={"format": "pt"})
        for k in out_tensors:
            renamed_wmap[k] = s
        n = len(out_tensors)
        del tensors, out_tensors
        print(f"[restore] rewrote {s}: {n} tensors -> language_model layout")
    print(f"[restore] finetuned shards rewritten ({len(renamed_wmap)} tensors)")

    # 3. merged index
    wmap = dict(renamed_wmap)
    for n in vis:
        wmap[n] = "model-visual.safetensors"
    total = int(fidx.get("metadata", {}).get("total_size", 0)) + vbytes
    with open(OUT / "model.safetensors.index.json", "w") as f:
        json.dump({"metadata": {"total_size": total}, "weight_map": wmap}, f, indent=1)
    print(f"[restore] merged index: {len(wmap)} tensors, total_size {total / 2**30:.1f} GiB")

    # 4. config: the original multimodal config verbatim, with sanity checks
    oc = json.load(open(SNAP / "config.json"))
    fc = json.load(open(FIN / "config.json"))
    if oc.get("architectures") != ["Qwen4MoeForConditionalGeneration"]:
        raise SystemExit(f"unexpected original architectures: {oc.get('architectures')}")
    if oc.get("model_type") != "qwen4_moe":
        raise SystemExit(f"unexpected original model_type: {oc.get('model_type')}")
    tc = oc.get("text_config", {})
    for k in ("hidden_size", "num_hidden_layers", "num_experts", "vocab_size",
              "num_attention_heads", "num_key_value_heads"):
        ov, fv = tc.get(k), fc.get(k)
        if ov is not None and fv is not None and ov != fv:
            raise SystemExit(f"config mismatch on {k}: original={ov} finetuned={fv}")
    with open(OUT / "config.json", "w") as f:
        json.dump(oc, f, indent=1)
    print("[restore] config = original multimodal verbatim (sanity checks passed)")

    # 5. tokenizer/processor files: symlink everything except weights/configs.
    # chat_template.jinja is SKIPPED on purpose: the original release ships
    # without it, and Qwen4VLProcessor rejects a Jinja template outright (it
    # renders via the tokenizer's Python encoder). The text dir keeps its copy
    # for the text toolchain; the multimodal dir must not have one.
    skip_prefixes = ("model-",)
    skip_names = {"config.json", "model.safetensors.index.json", "CONVERT_DONE",
                  "generation_config.json", "chat_template.jinja"}
    linked = 0
    for p in sorted(TXT.iterdir()):
        if p.name in skip_names or p.name.startswith(skip_prefixes) or p.name.startswith("README"):
            continue
        dst = OUT / p.name
        if not dst.exists():
            os.symlink(p, dst)
            linked += 1
    # generation config from the finetuned dir
    if not (OUT / "generation_config.json").exists() and (FIN / "generation_config.json").exists():
        os.symlink(FIN / "generation_config.json", OUT / "generation_config.json")
        linked += 1
    print(f"[restore] symlinked {linked} tokenizer/processor/generation files from {TXT}")

    (OUT / "VISION_RESTORE_DONE").write_text(
        "vision folded back from the original HF cache (333 model.visual.* tensors); "
        "mtp.* intentionally absent (no transformers class uses it)\n")
    print(f"[restore] DONE -> {OUT}")


if __name__ == "__main__":
    main()