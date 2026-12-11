#!/usr/bin/env python
"""Fetch MMMU validation into local items + images for the paired vision eval.

MMMU (MMMU/MMMU on HF, Apache-2.0, public) — college-level multimodal MCQ
across 30 subjects. The validation split is 30 rows per subject config
(~900 total) WITH answers: the `answer` field is the option LETTER, so
scoring is exact-match and judge-free.

Schema per row: id, question (contains <image N> markers), options (list),
image_1..image_7 (PIL images or None), answer, subfield, question_type.

Builds:
  mmmu/mmmu_items.jsonl         -- all validation items, images extracted
  mmmu/mmmu_items_subset.jsonl  -- stratified 10/subject (seed 42), ~300 items
  mmmu/images/                  -- extracted images (RGB png)

The subset is the overnight paired run (original vs finetuned+vision);
the full items file is the extension if the subset shows parity.
"""
import ast
import json
import random
from collections import defaultdict
from pathlib import Path

from datasets import load_dataset, get_dataset_config_names

OUT = Path("/home/user/pocketrl/mmmu")
IMG = OUT / "images"
OUT.mkdir(parents=True, exist_ok=True)
IMG.mkdir(parents=True, exist_ok=True)

PER_SUBJECT = 10
SEED = 42


def main():
    subjects = sorted(get_dataset_config_names("MMMU/MMMU"))
    print(f"[fetch] {len(subjects)} subject configs")

    items = []
    bad_answers = []
    for cfg in subjects:
        ds = load_dataset("MMMU/MMMU", cfg, split="validation")
        n_img_total = 0
        for row in ds:
            imgs = []
            for k in range(1, 8):
                im = row.get(f"image_{k}")
                if im is not None:
                    p = IMG / f"{row['id']}_img{k}.png"
                    im.convert("RGB").save(p)
                    imgs.append(str(p))
                    n_img_total += 1
            ans = str(row.get("answer", "")).strip().upper()
            qtype = row.get("question_type", "") or ""
            # The parquet stores `options` as a STRING holding a Python list
            # repr ("['$63,020', ...]") -- parse it as a list, not chars.
            try:
                opts = ast.literal_eval(row["options"])
                opts = [str(o) for o in opts] if isinstance(opts, list) else [str(opts)]
            except Exception:
                opts = [str(row["options"])]
            # MCQ = multiple-choice question_type AND a single letter answer
            # A..I that maps to a real option position (option counts run
            # 2..9) AND no <image> markers in the options (16 items have
            # image options whose prompt mapping is ambiguous -- documented
            # exclusion). Open-ended items (numeric/string answers) fail the
            # letter test and drop out.
            is_mcq = (qtype == "multiple-choice" and len(ans) == 1 and ans.isalpha()
                      and ans <= "I"
                      and (ord(ans) - 64) <= len(opts)
                      and not any("<image" in o for o in opts))
            if not is_mcq:
                bad_answers.append((row["id"], ans[:20], qtype, len(opts)))
            items.append({
                "id": row["id"],
                "subject": cfg,
                "subfield": row.get("subfield", "") or "",
                "question": row["question"],
                "n_images": len(imgs),
                "images": imgs,
                "options": opts,
                "correct_letter": ans,
                "question_type": qtype,
                "is_mcq": is_mcq,
            })
        print(f"[fetch] {cfg}: {len(ds)} items, {n_img_total} images")

    with open(OUT / "mmmu_items.jsonl", "w") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"[fetch] wrote {len(items)} items -> {OUT/'mmmu_items.jsonl'}")

    if bad_answers:
        print(f"[fetch] NOTE: {len(bad_answers)} excluded from the MCQ pool "
              f"(open-ended / image-options / letter mismatch): {bad_answers[:5]}")

    # stratified subset: PER_SUBJECT per subject FROM THE MCQ POOL, seed 42
    rng = random.Random(SEED)
    by_sub = defaultdict(list)
    for it in items:
        if it["is_mcq"]:
            by_sub[it["subject"]].append(it)
    subset = []
    for s in sorted(by_sub):
        pool = list(by_sub[s])
        rng.shuffle(pool)
        subset.extend(pool[:PER_SUBJECT])
    with open(OUT / "mmmu_items_subset.jsonl", "w") as f:
        for it in subset:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"[fetch] wrote {len(subset)}-item stratified subset "
          f"({PER_SUBJECT}/subject, seed {SEED}) -> {OUT/'mmmu_items_subset.jsonl'}")

    # stats
    from collections import Counter
    mcq = [it for it in items if it["is_mcq"]]
    print(f"[fetch] MCQ items: {len(mcq)}/{len(items)} "
          f"(excluded {len(items) - len(mcq)} open-ended/odd)")
    qtypes = Counter(it["question_type"] for it in items)
    print(f"[fetch] question_type values: {dict(qtypes)}")
    maxlen = max(len(it["options"]) for it in items)
    print(f"[fetch] max options per item: {maxlen}")
    letters = Counter(it["correct_letter"] for it in mcq)
    print(f"[fetch] MCQ answer-letter distribution: {dict(sorted(letters.items()))}")
    nimgs = Counter(it["n_images"] for it in items)
    print(f"[fetch] images-per-item: {dict(sorted(nimgs.items()))}")
    multi = sum(1 for it in items if it["n_images"] > 1)
    print(f"[fetch] multi-image items: {multi}/{len(items)}")
    sl = Counter(it["correct_letter"] for it in subset)
    print(f"[fetch] subset letters: {dict(sorted(sl.items()))}")


if __name__ == "__main__":
    main()