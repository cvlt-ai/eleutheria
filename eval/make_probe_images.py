#!/usr/bin/env python
"""Synthetic vision probes with exact ground truth (no downloads, no licensing).

~10 images whose content is known by construction, each with a short-answer
question. The probe scores itself; the same set can be run against the original
multimodal checkpoint (--checkpoint <original>) for a paired read. Automatic
scoring is a first pass -- responses are also eyeballed by hand.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

OUT = Path("/home/user/pocketrl/vision_probe")
IMG = OUT / "images"
IMG.mkdir(parents=True, exist_ok=True)

probes = []


def save_fig(fig, pid):
    p = IMG / f"{pid}.png"
    fig.savefig(p, dpi=100, bbox_inches="tight")
    plt.close(fig)
    return p


# 1. bar chart with labeled values
fig, ax = plt.subplots(figsize=(5, 4))
cats, vals = ["A", "B", "C", "D"], [12, 7, 19, 3]
ax.bar(cats, vals, color="#4477aa")
for i, v in enumerate(vals):
    ax.text(i, v + 0.4, str(v), ha="center")
ax.set_ylim(0, 22)
ax.set_title("Values by category")
probes.append({"id": "bar_chart", "image": str(save_fig(fig, "bar_chart")),
               "question": "Look at the bar chart. Which category has the highest value, and what is that value? Answer briefly.",
               "ground_truth": ["C", "19"], "match": "all_substrings"})

# 2. rendered sentence
fig, ax = plt.subplots(figsize=(6, 1.6))
ax.axis("off")
ax.text(0.5, 0.5, "The capital of Australia is Canberra", ha="center", va="center", fontsize=20)
probes.append({"id": "text_sentence", "image": str(save_fig(fig, "text_sentence")),
               "question": "What sentence appears in this image? Answer with the sentence.",
               "ground_truth": ["capital of Australia is Canberra"], "match": "casefold_substring"})

# 3. shape counting
img = Image.new("RGB", (512, 384), "white")
d = ImageDraw.Draw(img)
for i in range(3):
    d.ellipse([40 + i * 90, 60, 120 + i * 90, 140], fill="red", outline="darkred")
for i in range(2):
    d.rectangle([320 + i * 90, 220, 390 + i * 90, 290], fill="blue", outline="darkblue")
p = IMG / "shapes.png"
img.save(p)
probes.append({"id": "shapes", "image": str(p),
               "question": "How many red circles are in this image? Answer with the number.",
               "ground_truth": ["3"], "match": "all_substrings"})

# 4. rendered arithmetic
fig, ax = plt.subplots(figsize=(4, 1.6))
ax.axis("off")
ax.text(0.5, 0.5, "17 + 25 = ?", ha="center", va="center", fontsize=32)
probes.append({"id": "arithmetic", "image": str(save_fig(fig, "arithmetic")),
               "question": "What is the result of the arithmetic expression shown? Answer with the number only.",
               "ground_truth": ["42"], "match": "all_substrings"})

# 5. line-chart crossing (2x+1 = -x+15 -> x = 14/3 ~ 4.67)
fig, ax = plt.subplots(figsize=(5, 4))
x = np.linspace(0, 10, 100)
ax.plot(x, 2 * x + 1, label="line 1")
ax.plot(x, -x + 15, label="line 2")
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.legend()
ax.grid(True, alpha=0.3)
probes.append({"id": "crossing", "image": str(save_fig(fig, "crossing")),
               "question": "Two lines cross in this chart. At approximately which x value do they cross? Answer with the number.",
               "ground_truth": None, "expect_num_range": [4.2, 5.2], "match": "number_in_range"})

# 6. color grid
img = Image.new("RGB", (400, 400), "white")
d = ImageDraw.Draw(img)
d.rectangle([10, 10, 190, 190], fill="green")
d.rectangle([210, 10, 390, 190], fill="yellow")
d.rectangle([10, 210, 190, 390], fill="purple")
d.rectangle([210, 210, 390, 390], fill="orange")
p = IMG / "color_grid.png"
img.save(p)
probes.append({"id": "color_grid", "image": str(p),
               "question": "In the 2x2 grid of colored squares, what color is the BOTTOM-RIGHT square? Answer with the color.",
               "ground_truth": ["orange"], "match": "casefold_substring"})

# 7. chart title with a value
fig, ax = plt.subplots(figsize=(5, 4))
ax.bar(["Q1", "Q2", "Q3"], [2.1, 3.4, 4.2], color="#66aa77")
ax.set_title("Q3 Revenue: $4.2M")
probes.append({"id": "title_value", "image": str(save_fig(fig, "title_value")),
               "question": "What does the title of this chart say? Answer with the title text.",
               "ground_truth": ["q3 revenue", "4.2"], "match": "casefold_substring"})

# 8. dot counting (7 dots)
img = Image.new("RGB", (512, 384), "white")
d = ImageDraw.Draw(img)
for (px, py) in [(60, 50), (150, 120), (240, 60), (330, 150), (420, 80), (100, 250), (300, 300)]:
    d.ellipse([px - 12, py - 12, px + 12, py + 12], fill="black")
p = IMG / "dots.png"
img.save(p)
probes.append({"id": "dots", "image": str(p),
               "question": "How many black dots are in this image? Answer with the number.",
               "ground_truth": ["7"], "match": "all_substrings"})

# 9. spatial relation (red square top-left, blue circle bottom-right)
img = Image.new("RGB", (512, 384), "white")
d = ImageDraw.Draw(img)
d.rectangle([60, 60, 160, 160], fill="red")
d.ellipse([340, 220, 460, 340], fill="blue")
p = IMG / "spatial.png"
img.save(p)
probes.append({"id": "spatial", "image": str(p),
               "question": "What shape and color is the object in the TOP-LEFT of this image? Answer briefly.",
               "ground_truth": ["red", "square"], "match": "casefold_substring"})

# 10. odd-one-out (3rd of 5 circles is red)
img = Image.new("RGB", (512, 256), "white")
d = ImageDraw.Draw(img)
for i in range(5):
    color = "red" if i == 2 else "gray"
    d.ellipse([40 + i * 90, 100, 100 + i * 90, 160], fill=color)
p = IMG / "odd_one_out.png"
img.save(p)
probes.append({"id": "odd_one_out", "image": str(p),
               "question": "One circle in this row is a different color. Which position (1-5, left to right) is it? Answer with the number.",
               "ground_truth": ["3"], "match": "all_substrings"})

with open(OUT / "probes.jsonl", "w") as f:
    for p in probes:
        f.write(json.dumps(p) + "\n")
print(f"wrote {len(probes)} probes -> {OUT / 'probes.jsonl'}")
for p in probes:
    print(f"  {p['id']:14s} {Path(p['image']).name}")