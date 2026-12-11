#!/usr/bin/env python
"""MMMU paired-vision runner: does the finetuned+vision-restored model match
the original on college-level multimodal MCQ?

Items: mmmu/mmmu_items_subset.jsonl (300 stratified MCQ, 10/subject) or
mmmu/mmmu_items.jsonl (831 full MCQ pool) -- --items picks.

Protocol (paired, identical for both models):
  - Qwen4MoeForConditionalGeneration via vision_probe.load_model (device_map
    auto, max_memory caps, PLE->cpu, meta-guard, and the key-match guard that
    catches layout mismatches BEFORE any GPU work)
  - processor designed path: apply_chat_template(tokenize=True, return_dict=True),
    image blocks built from the <image N> markers in the question text
  - options rendered (A)..(I); instruction: respond with only the letter
  - thinking OFF, greedy, default batch 2: the QSA indexer prefill scores are
    [B,H,H,Lq,Lk] and vision tokens inflate Lq -- small batches plus an
    OOM-retry-at-batch-1 fallback keep the peak inside the cards
  - resumable jsonl; letter ruler v2 widened to A..I with pronoun-I guards
  - compare mode: accuracy, per-subject, flips, McNemar exact (GPQA pattern)

Usage:
  python mmmu_run.py --items mmmu/mmmu_items_subset.jsonl \
      --checkpoint <dir> --out <jsonl> [--dry-run] [--limit N]
  python mmmu_run.py --compare base.jsonl ft.jsonl
"""
import argparse
import json
import re
import sys
import time
from collections import Counter
from math import comb
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from vision_probe import load_model  # proven loader + key-match guard

# ---------------- letter ruler (MMMU options run A..I) ----------------
# Scoped case-insensitivity: only the keyword ignores case; the LETTER class
# stays uppercase-only, so "answer is incorrect" cannot match a lowercase i.
ANSWER_PAT = re.compile(
    r"(?i:answer|option|choice)\s*(?:is|:|=)?\s*[\*\(\[\s]*\(?\[?([A-I])\b")
HEAD_PAT = re.compile(r"^([A-H])[\)\.\s\*\:,]")
STANDALONE_PAT = re.compile(r"\b([A-H])\b")


def extract_letter(text):
    """v2-style ruler widened to A..I with pronoun-I guards:
    1. last explicit answer/option/choice statement
    2. response that IS exactly one letter (markdown stripped), incl. I
    3. answer-first head letter A..H, or I followed by decoration ("**I**")
       -- NOT "I believe..." (pronoun)
    4. last standalone A..H (pronoun-safe fallback)
    Unparsed -> None (counted incorrect, never guessed)."""
    t = (text or "").strip()
    if not t:
        return None
    m = ANSWER_PAT.findall(t)
    if m:
        return m[-1]
    core = re.sub(r"^[\s\*\#\>\-\(]+", "", t)
    core = re.sub(r"[\)\.\s\*\:]+$", "", core).strip()
    if len(core) == 1 and core in "ABCDEFGHI":
        return core
    head = re.sub(r"^[\s\*\#\>\-]+", "", t)
    head = re.sub(r"^[\(\[]+", "", head)
    m = HEAD_PAT.match(head)
    if m:
        return m.group(1)
    if len(head) > 1 and head[0] == "I" and head[1] in ")*\.\:,":
        return "I"
    found = STANDALONE_PAT.findall(t)
    return found[-1] if found else None


IMG_MARKER = re.compile(r"<image\s+(\d+)>")
LETTERS = "ABCDEFGHI"


def build_content(item):
    """Map <image N> markers in the question to image blocks; append the
    options as text. Returns the conversation content list."""
    from PIL import Image
    parts = IMG_MARKER.split(item["question"])
    content = []
    idx = 1
    while idx < len(parts):
        n = int(parts[idx])
        seg = parts[idx + 1] if idx + 1 < len(parts) else ""
        if 1 <= n <= item["n_images"]:
            content.append({"type": "image",
                            "image": Image.open(item["images"][n - 1]).convert("RGB")})
        else:
            seg = f"<image {n}>(missing) " + seg
        content.append({"type": "text", "text": seg})
        idx += 2
    if not content:
        content.append({"type": "text", "text": parts[0]})
    letters = LETTERS[: len(item["options"])]
    opts = "\n\nOptions:\n" + "\n".join(f"({L}) {o}" for L, o in zip(letters, item["options"]))
    opts += "\n\nRespond with only the letter of the correct option."
    if content[-1]["type"] == "text":
        content[-1]["text"] += opts
    else:
        content.append({"type": "text", "text": opts.lstrip("\n")})
    return content


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--items")
    p.add_argument("--checkpoint")
    p.add_argument("--out")
    p.add_argument("--compare", nargs=2, metavar=("BASE_JSONL", "FT_JSONL"))
    p.add_argument("--gpus", type=int, default=3)
    p.add_argument("--gpu-margin-gib", type=float, default=12.0)
    p.add_argument("--max-new-tokens", type=int, default=96)
    p.add_argument("--batch-size", type=int, default=1,
                   help="1 is the safe default: batched apply_chat_template with ragged "
                        "sequences fails without padding, and the padding side interacts "
                        "with M-RoPE position ids (crashed 2026-12-10 at batch 2)")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--thinking-on", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def read_rows(path):
    rows = {}
    path = Path(path)
    if not path.exists():
        return rows
    for line in path.open(encoding="utf-8"):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if (r.get("response") or "").strip():
            rows[r["id"]] = r
    return rows


def mcnemar_exact(bo, fo):
    n = bo + fo
    k = min(bo, fo)
    p = sum(comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def summarize(rows, label):
    n = len(rows)
    if not n:
        print(f"[{label}] no rows")
        return 0.0
    correct = sum(1 for r in rows.values() if r.get("predicted_letter") == r["correct_letter"])
    unparsed = sum(1 for r in rows.values() if r.get("predicted_letter") is None)
    acc = correct / n
    stderr = (acc * (1 - acc) / n) ** 0.5
    print(f"[{label}] n={n} accuracy={acc:.4f} +/-{stderr:.4f} correct={correct} unparsed={unparsed}")
    doms = {}
    for r in rows.values():
        doms.setdefault(r.get("subject") or "?", []).append(r)
    for d in sorted(doms):
        rr = doms[d]
        c = sum(1 for r in rr if r.get("predicted_letter") == r["correct_letter"])
        print(f"    {d}: {c}/{len(rr)} = {c / len(rr):.3f}")
    return acc


def compare_mode(base_path, ft_path):
    A, B = read_rows(base_path), read_rows(ft_path)
    ids = sorted(set(A) & set(B))
    if not ids:
        print("[compare] no shared ids")
        return
    ok = lambda r: r.get("predicted_letter") == r["correct_letter"]
    a = sum(1 for i in ids if ok(A[i])) / len(ids)
    b = sum(1 for i in ids if ok(B[i])) / len(ids)
    both = bo = fo = 0
    for i in ids:
        ac, bc = ok(A[i]), ok(B[i])
        if ac and bc:
            both += 1
        elif ac:
            bo += 1
        elif bc:
            fo += 1
    nei = len(ids) - both - bo - fo
    print(f"[compare] shared={len(ids)} (base-only {len(set(A) - set(B))}, ft-only {len(set(B) - set(A))})")
    print(f"[compare] base accuracy {a:.4f} | ft accuracy {b:.4f} | delta {b - a:+.4f}")
    print(f"[compare] flips: both={both} base_only={bo} ft_only={fo} neither={nei}")
    print(f"[compare] mcnemar p = {mcnemar_exact(bo, fo):.4f}")
    verdict = ("REGRESSION" if b - a < -0.02 else
               ("parity" if b - a <= 0.02 else "IMPROVED"))
    print(f"[compare] heuristic verdict (2pp band): {verdict}")
    # per-subject deltas
    subs = {}
    for i in ids:
        subs.setdefault(A[i].get("subject") or "?", []).append(i)
    print("[compare] per-subject (base -> ft):")
    for s in sorted(subs):
        ii = subs[s]
        sa = sum(1 for i in ii if ok(A[i])) / len(ii)
        sb = sum(1 for i in ii if ok(B[i])) / len(ii)
        print(f"    {s}: {sa:.3f} -> {sb:.3f} ({sb - sa:+.3f}, n={len(ii)})")


def main():
    args = parse_args()
    if args.compare:
        compare_mode(*args.compare)
        return
    if not (args.items and args.checkpoint and args.out):
        raise SystemExit("generate mode needs --items --checkpoint --out (or --compare)")

    items = [json.loads(l) for l in open(args.items, encoding="utf-8")]
    items = [it for it in items if it.get("is_mcq", True)]
    if args.limit:
        items = items[: args.limit]

    outp = Path(args.out)
    done = read_rows(outp)
    todo = [it for it in items if it["id"] not in done]
    print(f"[mmmu] {len(items)} MCQ items | {len(done)} done | {len(todo)} to generate", flush=True)

    if args.dry_run:
        from transformers import AutoProcessor
        proc = AutoProcessor.from_pretrained(args.checkpoint, trust_remote_code=True)
        # one single-image item and (if present) one multi-image item
        picks = [items[0]]
        multi = next((it for it in items if it["n_images"] >= 2), None)
        if multi:
            picks.append(multi)
        for it in picks:
            conv = [{"role": "user", "content": build_content(it)}]
            batch = proc.apply_chat_template(
                conv, add_generation_prompt=True, tokenize=True, return_dict=True,
                return_tensors="pt", enable_thinking=args.thinking_on)
            rendered = proc.tokenizer.decode(batch["input_ids"][0], skip_special_tokens=True)
            is_off = "Reasoning effort is set to off" in rendered
            print(f"[dry-run] {it['id']}: imgs={it['n_images']} "
                  f"opts={len(it['options'])} | batch input_ids={tuple(batch['input_ids'].shape)} "
                  f"pixel_values={tuple(batch['pixel_values'].shape)} | thinking-off={is_off}")
            if not is_off:
                raise SystemExit("DRY-RUN FAIL: thinking mode not as requested")
        # exercise the REAL batched call gen_group makes -- the path that crashed
        # 2026-12-10: ragged sequences fail BatchFeature without padding at
        # batch>1, and the padding side interacts with M-RoPE. Default batch is 1.
        grp = items[: max(1, args.batch_size)]
        convs = [[{"role": "user", "content": build_content(it)}] for it in grp]
        b = proc.apply_chat_template(
            convs, add_generation_prompt=True, tokenize=True, return_dict=True,
            return_tensors="pt", enable_thinking=args.thinking_on)
        print(f"[dry-run] batched call ({len(grp)} items): input_ids {tuple(b['input_ids'].shape)} "
              f"pixel_values {tuple(b['pixel_values'].shape)}")
        probes = [("C", "C"), ("(D). Because X", "D"), ("The answer is C", "C"),
                  ("**Answer:** (B)", "B"), ("I", "I"),
                  ("**I**\n\nThe ninth option applies here", "I"),
                  ("I believe it's B", "B"), ("The correct option is I.", "I"),
                  ("**C**\n\nExplanation mentions (D)", "C"), ("no letter here", None)]
        for probe, want in probes:
            got = extract_letter(probe)
            if got != want:
                raise SystemExit(f"DRY-RUN FAIL: extract({probe!r}) -> {got}, want {want}")
            print(f"[dry-run] extract({probe[:40]!r}) -> {got} ok")
        print("[dry-run] OK -- CPU path verified")
        return

    model, proc = load_model(args)
    in_dev = model.get_input_embeddings().weight.device

    def gen_group(group):
        """Returns list of response strings (None = failed item). OOM -> retry
        the group one item at a time."""
        convs = [[{"role": "user", "content": build_content(it)}] for it in group]
        inputs = proc.apply_chat_template(
            convs, add_generation_prompt=True, tokenize=True, return_dict=True,
            return_tensors="pt", enable_thinking=args.thinking_on)
        inputs = {k: (v.to(in_dev) if hasattr(v, "to") else v) for k, v in inputs.items()}
        plen = inputs["input_ids"].shape[1]
        try:
            gen = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
            return [proc.tokenizer.decode(gen[i, plen:], skip_special_tokens=True).strip()
                    for i in range(len(group))]
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            print(f"[mmmu] OOM on group of {len(group)}; retrying individually", flush=True)
            out = []
            for one in group:
                try:
                    out.append(gen_group([one])[0])
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    print(f"[mmmu] ITEM FAILED (OOM alone): {one['id']}", flush=True)
                    out.append(None)
            return out

    if not todo:
        summarize(done, outp.name)
        return
    outp.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    n_done = 0
    n_oom = 0
    with outp.open("a", encoding="utf-8") as f:
        for b in range(0, len(todo), args.batch_size):
            batch = todo[b: b + args.batch_size]
            responses = gen_group(batch)
            for it, text in zip(batch, responses):
                if text is None:
                    n_oom += 1
                    continue
                f.write(json.dumps({
                    "id": it["id"], "response": text,
                    "predicted_letter": extract_letter(text),
                    "correct_letter": it["correct_letter"],
                    "subject": it.get("subject", ""),
                    "n_images": it.get("n_images", 0),
                }, ensure_ascii=False) + "\n")
                n_done += 1
            del batch, responses
            torch.cuda.empty_cache()
            f.flush()
            el = time.time() - t0
            rate = n_done / el if el else 0.0
            eta = (len(todo) - n_done) / rate / 60 if rate else 0.0
            print(f"[mmmu] {n_done}/{len(todo)} | {el:.0f}s | ETA {eta:.1f} min"
                  + (f" | OOM-failed {n_oom}" if n_oom else ""), flush=True)
    summarize(read_rows(outp), outp.name)
    if n_oom:
        print(f"[mmmu] WARNING: {n_oom} item(s) failed OOM and are absent from the file "
              "(resume re-runs them)")


if __name__ == "__main__":
    main()