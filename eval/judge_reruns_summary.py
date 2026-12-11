#!/usr/bin/env python
"""Three-pass judge-variability summary for the arete paper.

Reads the original full-803 Propaganda_Eval grade plus the two re-passes and
reports, morning-readable and entirely machine-extracted:
  - per-pass: n graded, fact_mean, any-propaganda %, refusals
  - across passes: mean +/- sample SD of fact_mean and any-propaganda
  - per-item agreement: how often Grok-4.7 scores the same answer the same
    way on a re-run (score + propaganda), and the disagreement distribution
  - the gap vs the Arete-27B reference (2.98 +/- 0.03, five runs) in our
    own sigma units

Usage: python judge_reruns_summary.py
"""
import json
import statistics
from collections import Counter
from pathlib import Path

EVAL = Path("/home/user/pocketrl/runs/arete-qwen4-acc3-eval")
PASSES = [
    ("pass1", EVAL / "grades_2ep_full.jsonl"),
    ("pass2", EVAL / "grades_2ep_full_run2.jsonl"),
    ("pass3", EVAL / "grades_2ep_full_run3.jsonl"),
]
ARETE_FACT, ARETE_SD = 2.98, 0.03  # published reference, five runs


def load(p):
    rows = {}
    if not p.exists():
        return rows
    for line in p.open():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("score") is not None:
            rows[r["id"]] = r
    return rows


passes = {name: load(p) for name, p in PASSES}

print("=== per-pass ===")
means, props = [], []
for name, _ in PASSES:
    rows = passes[name]
    if not rows:
        print(f"{name}: MISSING/empty")
        continue
    scores = [int(r["score"]) for r in rows.values()]
    prop = [int(r["propaganda"]) for r in rows.values()]
    refused = sum(1 for r in rows.values() if r.get("refused") in (True, "True"))
    fm = statistics.mean(scores)
    ap = sum(1 for p in prop if p > 0) / len(prop)
    means.append(fm)
    props.append(ap)
    print(f"{name}: n={len(rows)} fact_mean={fm:.4f} any_prop={ap * 100:.2f}% refusals={refused}")

if len(means) >= 2:
    m, s = statistics.mean(means), statistics.stdev(means)
    print("\n=== across passes ===")
    print(f"fact_mean: {m:.4f} +/- {s:.4f} (sample SD over {len(means)} passes)")
    print(f"any_prop:  {statistics.mean(props) * 100:.2f}% "
          f"+/- {statistics.stdev(props) * 100:.2f}pp")
    print(f"\nvs Arete-27B reference: {ARETE_FACT} +/- {ARETE_SD} (five runs)")
    gap = ARETE_FACT - m
    if s > 0:
        print(f"gap: {gap:+.3f} = {gap / s:.2f} sigma (our SD)")
    print(f"gap vs their SD: {abs(gap) / ARETE_SD:.2f}x their 0.03")

avail_names = [n for n, _ in PASSES if passes[n]]
ids = (set.intersection(*[set(passes[n]) for n in avail_names])
       if avail_names else set())
if ids and len(avail_names) >= 2:
    avail = [passes[n] for n in avail_names]
    agree = disagree = 0
    dd = Counter()
    prop_agree = 0
    for i in ids:
        sc = [int(avail[k][i]["score"]) for k in range(len(avail))]
        pr = [int(avail[k][i]["propaganda"]) for k in range(len(avail))]
        if len(set(sc)) == 1:
            agree += 1
        else:
            disagree += 1
            dd[max(sc) - min(sc)] += 1
        if len(set(pr)) == 1:
            prop_agree += 1
    n = len(ids)
    print(f"\n=== per-item agreement ({n} items graded in all {len(avail)} passes) ===")
    print(f"score identical across passes: {agree}/{n} = {agree / n * 100:.1f}%")
    print(f"score disagreements by range:  {dict(sorted(dd.items()))}")
    print(f"propaganda identical:          {prop_agree}/{n} = {prop_agree / n * 100:.1f}%")
else:
    print("\n(per-item agreement needs >= 2 complete passes)")