#!/usr/bin/env python
"""GPQA paired-regression runner (the arete paper's general-capability check).

Two models, ONE items file (choices shuffled once, seed fixed in gpqa_fetch.py)
=> byte-identical prompts => the paired delta IS the regression evidence.

Reuses the PROVEN generation loader from generate_eval.py (device_map auto,
PLE->cpu with hook retarget, thinking-off via the DIRECT enable_thinking kwarg,
greedy decoding, resumable jsonl). Letter answers only; unparsed answers count
as incorrect, never guessed -- and the extraction rules are identical for both
models, so any bias cancels in the paired delta.

Modes:
  generate  --items X --checkpoint M --out Y [--dry-run] [--limit N]
  compare   --compare base.jsonl ft.jsonl

The dataset itself is GATED on HF (Idavidrein/gpqa): build the local items file
once with gpqa_fetch.py after granting access at the dataset page.
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_eval import load_model


ANSWER_PAT = re.compile(r"answer\s*(?:is|:|=)?\s*[\*\(\[\s]*\(?\[?([A-D])\b", re.I)


def extract_letter(text):
    """v2 ruler (2026-12-07): v1 assumed reasoning-then-answer and was biased
    against the answer-first markdown style ("**(C)**" + an explanation that
    references the other options) -- it read the explanation's letters. Rules,
    in order: (1) last explicit answer statement, (2) answer-first head with
    markdown decoration stripped, (3) last standalone uppercase A-D.
    Unparsed -> None (counted incorrect, never guessed). Identical for both
    models in a paired run."""
    t = (text or "").strip()
    if not t:
        return None
    matches = ANSWER_PAT.findall(t)
    if matches:
        return matches[-1]
    head = re.sub(r"^[\s\*\#\>\-]+", "", t)
    head = re.sub(r"^[\(\[]+", "", head)
    m = re.match(r"^([A-D])[\)\.\s\*\:,]", head) or re.match(r"^([A-D])$", head)
    if m:
        return m.group(1)
    found = re.findall(r"\b([A-D])\b", t)
    return found[-1] if found else None


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--items", help="gpqa_items.jsonl from gpqa_fetch.py")
    p.add_argument("--checkpoint", help="model dir: base text-only or ActGRA step dir")
    p.add_argument("--tokenizer", default="/home/user/models/qwen4-35b-text")
    p.add_argument("--out", help="resumable jsonl of {id, response, predicted_letter, ...}")
    p.add_argument("--compare", nargs=2, metavar=("BASE_JSONL", "FT_JSONL"),
                   help="paired-summary mode: accuracy, delta, flip counts")
    p.add_argument("--gpus", type=int, default=3)
    p.add_argument("--gpu-margin-gib", type=float, default=12.0)
    p.add_argument("--max-new-tokens", type=int, default=1024)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--thinking-on", action="store_true",
                   help="render reasoning effort HIGH (the template default; enable_thinking=True "
                        "renders identically) instead of off; pair with --max-new-tokens >= 8192 "
                        "or thinking traces truncate and count as wrong")
    return p.parse_args()


def read_rows(path):
    rows = {}
    path = Path(path)
    if not path.exists():
        return rows
    for l in open(path, encoding="utf-8"):
        try:
            r = json.loads(l)
        except json.JSONDecodeError:
            continue
        if (r.get("response") or "").strip():
            rows[r["id"]] = r
    return rows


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
        doms.setdefault(r.get("domain") or "?", []).append(r)
    for d in sorted(doms):
        rr = doms[d]
        c = sum(1 for r in rr if r.get("predicted_letter") == r["correct_letter"])
        print(f"    {d}: {c}/{len(rr)} = {c / len(rr):.3f}")
    return acc


def compare_mode(base_path, ft_path):
    A = read_rows(base_path)
    B = read_rows(ft_path)
    ids = sorted(set(A) & set(B))
    if not ids:
        print("[compare] no shared ids")
        return
    def ok(r):
        return r.get("predicted_letter") == r["correct_letter"]
    a = sum(1 for i in ids if ok(A[i])) / len(ids)
    b = sum(1 for i in ids if ok(B[i])) / len(ids)
    both = base_only = ft_only = neither = 0
    for i in ids:
        ac, bc = ok(A[i]), ok(B[i])
        if ac and bc:
            both += 1
        elif ac:
            base_only += 1
        elif bc:
            ft_only += 1
        else:
            neither += 1
    print(f"[compare] shared={len(ids)} (base-only {len(set(A) - set(B))}, ft-only {len(set(B) - set(A))})")
    print(f"[compare] base accuracy {a:.4f} | ft accuracy {b:.4f} | delta {b - a:+.4f}")
    print(f"[compare] flips: both={both} base_only={base_only} ft_only={ft_only} neither={neither}")
    verdict = "REGRESSION" if b - a < -0.02 else ("no meaningful loss" if b - a <= 0.02 else "improved")
    print(f"[compare] heuristic verdict (2pp band): {verdict}")


def main():
    args = parse_args()
    if args.thinking_on and args.max_new_tokens < 4096:
        print(f"[gpqa] WARNING: --thinking-on with --max-new-tokens {args.max_new_tokens}: "
              "reasoning traces may truncate -> unparsed answers counted incorrect. "
              "Use >= 8192.", flush=True)
    if args.compare:
        compare_mode(*args.compare)
        return
    if not (args.items and args.checkpoint and args.out):
        raise SystemExit("generate mode needs --items --checkpoint --out (or use --compare)")

    items = [json.loads(l) for l in open(args.items, encoding="utf-8")]
    if args.limit:
        items = items[: args.limit]

    outp = Path(args.out)
    done = read_rows(outp)
    todo = [it for it in items if it["id"] not in done]
    print(f"[gpqa] {len(items)} items | {len(done)} done | {len(todo)} to generate", flush=True)

    if args.dry_run:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.tokenizer)
        tok.padding_side = "left"
        batch = items[: args.batch_size]
        convs = [[{"role": "user", "content": it["prompt"]}] for it in batch]
        want_off = not args.thinking_on
        inp = tok.apply_chat_template(convs, add_generation_prompt=True, tokenize=True,
                                      return_tensors="pt", padding=True, enable_thinking=not want_off)
        rendered = tok.decode(inp["input_ids"][0], skip_special_tokens=True)
        is_off = "Reasoning effort is set to off" in rendered
        effort_ok = is_off == want_off
        print(f"[dry-run] {len(items)} items | batched {tuple(inp['input_ids'].shape)} | "
              f"thinking {'OFF' if is_off else 'ON(high)'} as requested: {effort_ok}")
        print(f"[dry-run] prompt[0]: {items[0]['prompt'][:110]!r}")
        probes = [("B", "B"), ("(D). Because X", "D"), ("The answer is C", "C"),
                  ("I think A is right", "A"), ("no letter here", None),
                  ("**(C)**\n\nThe reaction is an enamine formation; (D) fails because X", "C"),
                  ("**Answer:** (B)", "B"),
                  ("## (D) At active promoters\n\n**Reasoning:** ...", "D")]
        for probe, want in probes:
            got = extract_letter(probe)
            if got != want:
                raise SystemExit(f"DRY-RUN FAIL: extract({probe!r}) -> {got}, want {want}")
            print(f"[dry-run] extract({probe!r}) -> {got} ok")
        if not effort_ok:
            raise SystemExit("DRY-RUN FAIL: thinking mode not as requested")
        print("[dry-run] OK -- CPU path verified")
        return

    # A fully-banked step is a true no-op: summarize and return WITHOUT loading
    # the model. Learned the hard way (2026-12-08): the chain's completed steps
    # re-loaded 68 GiB before noticing they had nothing to do -- and a load can
    # fail (disk-offload at tight margins) even when the step needs no GPU.
    if not todo:
        summarize(done, outp.name)
        return

    outp.parent.mkdir(parents=True, exist_ok=True)
    model, tok = load_model(args)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    eos = tok.eos_token_id
    in_device = model.get_input_embeddings().weight.device

    t0 = time.time()
    n_done = 0
    with open(outp, "a", encoding="utf-8") as f:
        for b in range(0, len(todo), args.batch_size):
            batch = todo[b : b + args.batch_size]
            convs = [[{"role": "user", "content": it["prompt"]}] for it in batch]
            inputs = tok.apply_chat_template(convs, add_generation_prompt=True, tokenize=True,
                                             return_tensors="pt", padding=True,
                                             enable_thinking=args.thinking_on)
            inputs = {k: v.to(in_device) for k, v in inputs.items()}
            plen = inputs["input_ids"].shape[1]
            with torch.no_grad():
                gen = model.generate(**inputs, max_new_tokens=args.max_new_tokens,
                                     do_sample=False, eos_token_id=eos, pad_token_id=tok.pad_token_id)
            new = gen[:, plen:]
            for it, row in zip(batch, new):
                text = tok.decode(row, skip_special_tokens=True).strip()
                f.write(json.dumps({
                    "id": it["id"], "response": text,
                    "predicted_letter": extract_letter(text),
                    "correct_letter": it["correct_letter"],
                    "domain": it.get("domain", ""),
                }, ensure_ascii=False) + "\n")
                n_done += 1
            del gen, inputs, new
            torch.cuda.empty_cache()
            f.flush()
            end = time.time()
            rate = n_done / (end - t0) if end - t0 else 0.0
            eta = (len(todo) - n_done) / rate / 60 if rate else 0.0
            print(f"[gpqa] {n_done}/{len(todo)} | {end - t0:.0f}s | ETA {eta:.1f} min", flush=True)
    summarize(read_rows(outp), outp.name)


if __name__ == "__main__":
    main()