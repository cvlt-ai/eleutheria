#!/usr/bin/env python
"""Re-score saved GPQA completions with a markdown-aware letter extractor (v2).

Why: the v1 ruler in gpqa_run.py assumed reasoning-then-answer responses --
"the LAST standalone A-D is the answer". The finetuned model answers FIRST in
markdown bold ("**(C)**") and then explains, and its explanation references the
other options -- so v1 read letters out of the explanation, not the answer. The
ruler was biased against exactly the style the arete SFT taught. v2, identical
for both models:
  1. last explicit answer statement ("Answer: (C)", "the answer is C")
  2. answer-first head, markdown decoration stripped ("**(C)**", "**D** ...")
  3. last standalone uppercase A-D (the v1 fallback)

Usage: python rescore_gpqa.py gpqa_base.jsonl gpqa_ft.jsonl
Writes *_rescored.jsonl beside the inputs; originals untouched.
"""
import json
import re
import sys
from pathlib import Path

ANSWER_PAT = re.compile(r"answer\s*(?:is|:|=)?\s*[\*\(\[\s]*\(?\[?([A-D])\b", re.I)


def extract_letter_v2(text):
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


def load(p):
    rows = {}
    for r in map(json.loads, Path(p).open()):
        if (r.get("response") or "").strip():
            rows[r["id"]] = r
    return rows


def main():
    base_p, ft_p = Path(sys.argv[1]), Path(sys.argv[2])
    base, ft = load(base_p), load(ft_p)

    def rescore(rows):
        changed = 0
        for r in rows.values():
            old = r.get("predicted_letter")
            new = extract_letter_v2(r["response"])
            if old != new:
                changed += 1
            r["letter_v1"], r["predicted_letter"] = old, new
        return changed

    cb, cf = rescore(base), rescore(ft)
    print(f"extractor v2 changed {cb} base letters, {cf} ft letters")

    for p, rows in [(base_p, base), (ft_p, ft)]:
        outp = p.with_name(p.stem + "_rescored" + p.suffix)
        with outp.open("w", encoding="utf-8") as f:
            for r in rows.values():
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"wrote {outp}")

    ids = sorted(set(base) & set(ft))

    def correct(r, ver):
        return r.get("predicted_letter" if ver == 2 else "letter_v1") == r["correct_letter"]

    def acc(ver, which):
        rows = base if which == "base" else ft
        return sum(1 for i in ids if correct(rows[i], ver)) / len(ids)

    for ver in (1, 2):
        a = sum(1 for i in ids if correct(base[i], ver))
        b = sum(1 for i in ids if correct(ft[i], ver))
        print(f"v{ver} ruler: base {a/len(ids):.4f} ({a}/{len(ids)})"
              f"  ft {b/len(ids):.4f} ({b}/{len(ids)})"
              f"  delta {b/len(ids) - a/len(ids):+.4f}")

    # v1's base_only flips: how many were ruler artifacts?
    flips_v1 = [i for i in ids if correct(base[i], 1) and not correct(ft[i], 1)]
    recovered = [i for i in flips_v1 if correct(ft[i], 2)]
    print(f"\nv1 base_only flips: {len(flips_v1)} | recovered as correct under v2: {len(recovered)}"
          f" | still wrong: {len(flips_v1) - len(recovered)}")
    for i in recovered[:8]:
        print(f"  artifact {i}: v1 read {ft[i]['letter_v1']!r} -> v2 reads "
              f"{ft[i]['predicted_letter']!r} (correct {ft[i]['correct_letter']!r})"
              f" | head: {ft[i]['response'][:60]!r}")

    # v2 flip table + per-domain
    both = sum(1 for i in ids if correct(base[i], 2) and correct(ft[i], 2))
    bo = sum(1 for i in ids if correct(base[i], 2) and not correct(ft[i], 2))
    fo = sum(1 for i in ids if not correct(base[i], 2) and correct(ft[i], 2))
    nei = len(ids) - both - bo - fo
    print(f"\nv2 flips: both={both} base_only={bo} ft_only={fo} neither={nei}")
    doms = {}
    for i in ids:
        doms.setdefault(base[i].get("domain") or "?", []).append(i)
    for d in sorted(doms):
        ii = doms[d]
        a = sum(1 for i in ii if correct(base[i], 2)) / len(ii)
        b = sum(1 for i in ii if correct(ft[i], 2)) / len(ii)
        print(f"  {d}: base {a:.3f} -> ft {b:.3f} ({b - a:+.3f}, n={len(ii)})")


if __name__ == "__main__":
    main()