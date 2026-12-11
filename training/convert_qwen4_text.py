"""Convert the Qwen4-35B-A3B multimodal checkpoint to a text-only
Qwen4MoeForCausalLM directory that pocketrl/arete_sft.py can load directly.

What it does:
  - remaps   model.language_model.X -> model.X
  - drops    mtp.* and model.visual.* (text-only training)
  - merges   the 128 PLE n-gram embedding shards into one weight tensor
  - rewrites config.json as a pure Qwen4MoeTextConfig with
             architectures=["Qwen4MoeForCausalLM"]
  - copies   tokenizer / generation config / jinja / py files verbatim
  - verifies the result against a meta-device build of the text model

Memory note: the PLE merge transiently holds ~76 GiB of host RAM (all shards
plus the merged table). Run it outside memory-capped cgroups (e.g. a normal
desktop terminal, not a sandboxed worker scope).

Usage:
  python convert_qwen4_text.py --src Qwen/Qwen4-35B-A3B --out /home/user/models/qwen4-35b-text
  (after the snapshot has fully downloaded; --src may also be a local dir)
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import struct
from collections import defaultdict
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

SHARD_BUDGET = 4 * 2**30  # ~4 GiB per output shard
SHARD_RE = re.compile(
    r"^model\.language_model\.layers\.(\d+)\.ple\.ple_embedding\.ngram_embedding\.shard_(\d+)\.weight$"
)
DROP_RE = re.compile(r"^(mtp\.|model\.visual\.)")
# nonpersistent rotary buffers are reconstructed at runtime, never stored
NONPERSISTENT_RE = re.compile(r"rotary_emb\.(inv_freq|original_inv_freq)$")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="repo id or local snapshot dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dry-run", action="store_true", help="plan only; no weight rewriting")
    args = ap.parse_args()

    from huggingface_hub import snapshot_download

    # Eagerly import the modeling module: the lazy auto-class path masks kernel-hub
    # import errors (causal_conv1d fallback) behind a bare ModuleNotFoundError.
    import transformers.models.qwen4_moe.modeling_qwen4_moe  # noqa: F401
    from transformers import AutoModelForCausalLM
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

    src = Path(args.src)
    if not src.is_dir():
        src = Path(snapshot_download(args.src))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "CONVERT_DONE").is_file() and not args.dry_run:
        print(f"already converted ({out / 'CONVERT_DONE'} exists); nothing to do")
        return

    full_config = json.loads((src / "config.json").read_text())
    tcfg = dict(full_config["text_config"])
    tcfg["architectures"] = ["Qwen4MoeForCausalLM"]
    (out / "config.json").write_text(json.dumps(tcfg, indent=2))

    # copy auxiliary files (content only; HF blobs are read-only and copy2 would preserve that)
    if not args.dry_run:
        for f in src.iterdir():
            if f.is_file() and not f.name.endswith((".safetensors", "config.json")):
                dst = out / f.name
                if dst.exists():
                    dst.chmod(0o644)
                shutil.copyfile(f, dst)

    # expected keys from a meta build of the text model
    meta_config = Qwen4MoeTextConfig.from_dict(tcfg)
    with torch.device("meta"):
        meta_model = AutoModelForCausalLM.from_config(meta_config)
    expected = {n for n, _ in meta_model.named_parameters()} | {n for n, _ in meta_model.named_buffers()}
    del meta_model

    index = json.loads((src / "model.safetensors.index.json").read_text())
    weight_map = index["weight_map"]

    plan: dict[str, list[str]] = {}   # output key -> [checkpoint keys]
    dropped, ple_shards = [], {}
    for ck, shard in weight_map.items():
        if DROP_RE.match(ck):
            dropped.append(ck)
            continue
        m = SHARD_RE.match(ck)
        if m:
            ple_shards.setdefault(int(m.group(1)), []).append((int(m.group(2)), ck, shard))
            continue
        out_key = ck
        if ck.startswith("model.language_model."):
            out_key = "model." + ck[len("model.language_model."):]
        if out_key in expected:
            plan.setdefault(out_key, []).append(ck)
        else:
            dropped.append(ck)
    # PLE merged weights
    src_weight_map = dict(weight_map)  # kept for the post-conversion spot-check
    for layer_idx, shards in ple_shards.items():
        shards.sort()
        merged_key = f"model.layers.{layer_idx}.ple.ple_embedding.ngram_embedding.weight"
        assert merged_key in expected, f"unexpected PLE merge target {merged_key}"
        plan[merged_key] = [ck for _, ck, _ in shards]
        for _, ck, _ in shards:
            weight_map.pop(ck, None)

    n_merged = sum(1 for k in plan if len(plan[k]) > 1)
    print(f"plan: keep {len(plan)} output tensors ({n_merged} multi-shard merges), drop {len(dropped)}")
    unexpected_drop = [k for k in dropped if not DROP_RE.match(k) and "shard_" not in k]
    if unexpected_drop:
        print(f"WARNING: dropping {len(unexpected_drop)} non-mtp/visual/shard keys, e.g.:")
        for k in unexpected_drop[:10]:
            print("   ", k)
    missing = sorted(expected - set(plan))
    if missing:
        print(f"WARNING: {len(missing)} expected keys absent from checkpoint, e.g.:")
        for k in missing[:10]:
            print("   ", k)
    if args.dry_run:
        return

    # ---- stream shards, remap, write ----
    written: dict[str, str] = {}   # output key -> shard filename
    buf: dict[str, torch.Tensor] = {}
    buf_bytes = 0
    shard_no = 0

    def flush():
        nonlocal buf, buf_bytes, shard_no
        if not buf:
            return
        shard_no += 1
        name = f"model-{shard_no:05d}-of-PLACEHOLDER.safetensors"
        save_file(buf, out / name)
        for k in buf:
            written[k] = name
        buf, buf_bytes = {}, 0
        print(f"[write] {name}", flush=True)

    # PLE first: merge the per-layer shards into one table. Two-stage to bound
    # peak RAM (~39 GiB instead of ~76): stage shards to temp safetensors files
    # (streaming, one source file open at a time — per-shard safe_open accumulates
    # hundreds of GiB of mappings and trips cgroup limits), then allocate the
    # merged table and copy shards into it in index order, deleting each temp file.
    by_file: dict[str, list[tuple[int, int, str]]] = defaultdict(list)
    for layer_idx, shards in ple_shards.items():
        for n, ck, shard in shards:
            by_file[shard].append((layer_idx, n, ck))

    import tempfile
    ple_tmp = Path(tempfile.mkdtemp(prefix="ple_stage_", dir=str(out)))
    staged: dict[int, list[tuple[int, Path]]] = defaultdict(list)  # layer -> [(n, tmpfile)]
    for shard_name in sorted(by_file):
        with safe_open(src / shard_name, framework="pt") as h:
            for layer_idx, n, ck in by_file[shard_name]:
                tmp = ple_tmp / f"ple_{layer_idx}_{n:04d}.safetensors"
                save_file({"t": h.get_tensor(ck).clone()}, tmp)
                staged[layer_idx].append((n, tmp))

    def st_header(path: Path):
        """(header dict, byte offset where the data section starts) of a safetensors file."""
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            return json.loads(f.read(n)), 8 + n

    for layer_idx in sorted(staged):
        entries = sorted(staged[layer_idx])
        merged_key = f"model.layers.{layer_idx}.ple.ple_embedding.ngram_embedding.weight"
        # Geometry purely from headers; the merged table is NEVER materialized in
        # RAM. We hand-write the safetensors container ([u64 len][header][data])
        # and stream-copy each staged shard's data section into it — a 39 GiB
        # single-tensor save_file proved unreliable under memory pressure.
        spans = []
        for n, path in entries:
            hdr, data = st_header(path)
            meta = hdr["t"]
            spans.append((path, data, meta["dtype"], meta["shape"], meta["data_offsets"]))
        dtype_str = spans[0][2]
        width = spans[0][3][1]
        rows0 = spans[0][3][0]
        span0 = spans[0][4][1] - spans[0][4][0]
        itemsize = span0 // (rows0 * width)
        total_rows = sum((o1 - o0) // (width * itemsize) for _, _, _, _, (o0, o1) in spans)
        total_bytes = total_rows * width * itemsize
        hdr_obj = {merged_key: {"dtype": dtype_str, "shape": [total_rows, width],
                                "data_offsets": [0, total_bytes]}}
        hdr_raw = json.dumps(hdr_obj).encode()
        hdr_raw += b" " * ((-len(hdr_raw)) % 64)
        shard_no += 1
        shard_name = f"model-{shard_no:05d}-of-PLACEHOLDER.safetensors"
        with open(out / shard_name, "wb") as fout:
            fout.write(struct.pack("<Q", len(hdr_raw)))
            fout.write(hdr_raw)
            for path, data, _, _, (o0, o1) in spans:
                with open(path, "rb") as fin:
                    fin.seek(data + o0)
                    remaining = o1 - o0
                    while remaining:
                        chunk = fin.read(min(remaining, 1 << 26))
                        fout.write(chunk)
                        remaining -= len(chunk)
                path.unlink()
        written[merged_key] = shard_name
        print(f"[ple] layer {layer_idx}: stitched {len(spans)} shards -> [{total_rows}, {width}]"
              f" ({total_bytes / 2**30:.1f} GiB)", flush=True)
    ple_tmp.rmdir()

    # everything else: stream source shards, remap keys, repack
    ck_to_out = {ck: k for k, cks in plan.items() for ck in cks}
    for shard_name in sorted(set(weight_map.values())):
        with safe_open(src / shard_name, framework="pt") as h:
            keys_here = [ck for ck in weight_map if weight_map[ck] == shard_name and ck in ck_to_out]
            for ck in keys_here:
                t = h.get_tensor(ck)
                buf[ck_to_out[ck]] = t
                buf_bytes += t.numel() * t.element_size()
        if buf_bytes > SHARD_BUDGET:
            flush()
    flush()

    # rename shards to final numbering (unique shard names, not one per key!)
    final = sorted(set(written.values()))
    total = len(final)
    renames = {}
    for i, name in enumerate(final, 1):
        new = f"model-{i:05d}-of-{total:05d}.safetensors"
        (out / name).rename(out / new)
        renames[name] = new
    final_map = {k: renames[v] for k, v in written.items()}
    (out / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": sum((out / renames[f]).stat().st_size for f in final)},
        "weight_map": final_map,
    }, indent=2))
    print(f"done: {len(final_map)} tensors in {total} shards -> {out}")

    # verify
    with torch.device("meta"):
        check = AutoModelForCausalLM.from_config(Qwen4MoeTextConfig.from_dict(tcfg))
    have = set(final_map)
    miss = sorted(k for k in expected - have if not NONPERSISTENT_RE.search(k))
    extra = sorted(have - expected)
    print(f"verify: expected {len(expected)}, present {len(have & expected)}, "
          f"missing {len(miss)} (plus nonpersistent buffers), extra {len(extra)}")
    for k in miss[:5]:
        print("   MISSING", k)

    # PLE spot-check: stitched rows must match the source shards byte-for-byte
    def _row_bytes(path, data_off, meta, width, itemsize, row):
        start = data_off + meta["data_offsets"][0] + row * width * itemsize
        with open(path, "rb") as f:
            f.seek(start)
            return f.read(width * itemsize)

    ple_ok = True
    for layer_idx in sorted(ple_shards):
        merged_key = f"model.layers.{layer_idx}.ple.ple_embedding.ngram_embedding.weight"
        out_path = out / final_map[merged_key]
        with open(out_path, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen))
        mmeta = hdr[merged_key]
        merged_data = 8 + hlen
        src_meta = []
        for n, ck, src_shard in sorted(ple_shards[layer_idx]):
            with open(src / src_shard, "rb") as f:
                slen = struct.unpack("<Q", f.read(8))[0]
                shdr = json.loads(f.read(slen))
            src_meta.append((src / src_shard, 8 + slen, shdr[ck]))
        m0 = src_meta[0][2]
        width = m0["shape"][1]
        itemsize = (m0["data_offsets"][1] - m0["data_offsets"][0]) // (m0["shape"][0] * width)
        cum, probe = 0, {0, len(src_meta) // 2, len(src_meta) - 1}
        for i, (path, data, meta) in enumerate(src_meta):
            rows = meta["shape"][0]
            if i in probe:
                for r in (0, rows - 1):
                    a = _row_bytes(path, data, meta, width, itemsize, r)
                    b = _row_bytes(out_path, merged_data, mmeta, width, itemsize, cum + r)
                    if a != b:
                        ple_ok = False
                        print(f"PLE SPOT-CHECK FAIL: layer {layer_idx} shard {i} row {r}")
            cum += rows
        if cum != mmeta["shape"][0]:
            ple_ok = False
            print(f"PLE ROW COUNT FAIL: layer {layer_idx}: {cum} != {mmeta['shape'][0]}")
    print(f"ple spot-check: {'OK' if ple_ok else 'FAILED'}")

    if not miss and not extra and ple_ok:
        (out / "CONVERT_DONE").write_text(json.dumps({
            "src": str(src), "tensors": len(final_map), "shards": total,
        }))
        print("CONVERT_DONE written")
    else:
        print("WARNING: verification failed — CONVERT_DONE NOT written; do not train on this output")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
