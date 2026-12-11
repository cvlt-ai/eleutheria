#!/usr/bin/env python
"""One-time fetch of the GATED GPQA dataset into a local items file for gpqa_run.py.

REQUIRES one human action: your HF account must be granted access at
    https://huggingface.co/datasets/Idavidrein/gpqa
(log in as the account on this box, click agree/request access; usually instant).
The dataset is gated on the Hub; nothing here bypasses that, and nothing should.

What it does: downloads the chosen split, shuffles each question's four choices
with a FIXED seed (default 42) so the base model and the finetuned model see
byte-identical prompts (paired comparison), and writes one JSON row per question:
    {id, prompt, correct_letter, domain, subdomain, split}

Run:
    /home/user/anaconda3/envs/pocketrl/bin/python gpqa_fetch.py \
        --split gpqa_diamond --out data/gpqa_items.jsonl
"""
import argparse
import json
import os
import random
import sys
from pathlib import Path

HF_KEY_FILE=Path("/home/user/.config/gpqa_hf_token")


def load_hf_token():
    """Read the user's HF token from the key file at runtime -- never from a
    shell command, never from a committed file. The cached
    ~/.cache/huggingface/token on this box belongs to a DIFFERENT account that
    lacks GPQA access; setting HF_TOKEN overrides it for this process."""
    if HF_KEY_FILE.exists():
        tok = HF_KEY_FILE.read_text().strip()
        if tok:
            os.environ["HF_TOKEN"] = tok
            os.environ.setdefault("HUGGING_FACE_HUB_TOKEN", tok)
            return True
    return False


def find_col(cols, *needs):
    for c in cols:
        cl = c.lower()
        if all(n in cl for n in needs):
            return c
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="gpqa_diamond",
                   choices=["gpqa_diamond", "gpqa_extended", "gpqa_main"])
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    from datasets import load_dataset
    if not load_hf_token():
        print(f"[fetch] WARNING: no token at {HF_KEY_FILE} -- falling back to cached auth")
    try:
        ds = load_dataset("Idavidrein/gpqa", args.split, split="train")
    except Exception as e:
        print(f"[fetch] FAILED: {e}")
        print("[fetch] if this says 'gated', grant access at the dataset page, then re-run.")
        sys.exit(1)

    cols = ds.column_names

    # GPQA ships its whole annotation pipeline: "Pre-Revision ..." and
    # "Extra Revised ..." variants sit alongside the final fields. Use ONLY
    # the exact final column names, with a tolerant fallback.
    def pick(*names):
        for n in names:
            if n in cols:
                return n
        return None

    qcol = pick("Question")
    ccol = pick("Correct Answer")
    wcols = [c for c in ("Incorrect Answer 1", "Incorrect Answer 2", "Incorrect Answer 3") if c in cols]
    if not wcols:
        wcols = sorted([c for c in cols
                        if ("incorrect" in c.lower() or "wrong" in c.lower())
                        and not c.lower().startswith(("pre-revision", "extra revised"))])[:3]
    dcol = pick("High-level domain", "Domain")
    scol = pick("Subdomain")
    if not qcol or not ccol or len(wcols) < 3:
        print(f"[fetch] could not locate answer columns; first 20: {cols[:20]}")
        sys.exit(1)

    rng = random.Random(args.seed)
    letters = ["A", "B", "C", "D"]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(out, "w", encoding="utf-8") as f:
        for i, r in enumerate(ds):
            choices = [r[ccol]] + [r[c] for c in wcols]
            idx = list(range(4))
            rng.shuffle(idx)
            shuffled = [choices[j] for j in idx]
            correct_letter = letters[idx.index(0)]
            choice_txt = "\n".join(f"({L}) {c}" for L, c in zip(letters, shuffled))
            prompt = (
                f"{r[qcol]}\n\nChoices:\n{choice_txt}\n\n"
                "Respond with only the letter of the correct choice (A, B, C, or D)."
            )
            f.write(json.dumps({
                "id": f"{args.split.replace('gpqa_', '')}:{i}",
                "prompt": prompt,
                "correct_letter": correct_letter,
                "domain": (r.get(dcol) if dcol else "") or "",
                "subdomain": (r.get(scol) if scol else "") or "",
                "split": args.split,
            }, ensure_ascii=False) + "\n")
            n += 1
    print(f"[fetch] wrote {n} items -> {out}")
    print(f"[fetch] columns used: q={qcol} correct={ccol} wrong={wcols} domain={dcol}")


if __name__ == "__main__":
    main()