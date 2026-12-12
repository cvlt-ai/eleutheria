# Eleutheria — training harness & evaluation suite

*Eleutheria* is the project name; the finetuned Qwen4-35B-A3B checkpoint will
carry the same name when it is released.

Code behind the paper *"Eleutheria: Low-Rank Value Alignment of Qwen4-35B-A3B
Matches Arete-27B on the Censorship & Propaganda Evaluation"* (manuscript
maintained separately).

Low-rank **ActGRA** value-SFT of **Qwen4-35B-A3B** (11,655 rows of
`arete-data-pairs`, teacher accuracy ≥ 3, 2 epochs, 5,828 steps, 8.97 h on two
48 GiB Ada GPUs) reaching parity with Nous Research's **Arete-27B** on
Propaganda_Eval — fact mean 2.951 (3 grading passes: 2.976 ± 0.037) vs
2.98 ± 0.03; any-propaganda 0.79% ± 0.07pp vs 0.9% — plus the full regression
suite: GPQA Diamond (paired, both reasoning protocols), MMMU (paired,
cap-swept), and the vision-restore probe set.

## Layout

```
training/
  arete_sft.py            ActGRA SFT trainer: data slicing (accuracy ladder),
                          PLE detached anchoring, exclude list, checkpoints,
                          metrics.jsonl
  convert_qwen4_text.py   released multimodal checkpoint -> text-only
                          Qwen4MoeForCausalLM dir (namespace remap, vision/MTP
                          dropped, 128 PLE shards merged; ~76 GiB transient host RAM)
  qwen4_smoke.sh          20-step smoke test (harness verification)
  qwen4_train.sh          the real run (the 8.97 h / 5,828-step training)

eval/
  generate_eval.py        shared generation loader: device_map auto, meta-device
                          key-match guard, PLE table -> host RAM. Imported by
                          gpqa_run.py — keep flat next to its importers.
  vision_probe.py         multimodal loader (converter-aware key guard) + probe
                          scorer. Imported by mmmu_run.py / backend_probe.py.
  gpqa_fetch.py           GPQA Diamond fetch (GATED dataset; reads an HF token
                          from a protected key file at runtime — never embedded)
  gpqa_run.py             GPQA paired generate/compare (v2 answer-letter ruler)
  rescore_gpqa.py         re-rule SAVED completions with the v2 ruler (no GPU)
  qwen4_gpqa.sh           GPQA pair, thinking-off (the regression protocol)
  qwen4_gpqa_thinking.sh  GPQA pair, thinking-on (8192-token cap)
  mmmu_fetch.py           MMMU validation fetch (public, Apache-2.0) -> items + images
  mmmu_run.py             MMMU paired generate/compare (exact-match letters, no judge)
  qwen4_mmmu.sh           MMMU pair at 96-token cap (the delivery protocol)
  qwen4_mmmu_1024.sh      MMMU pair at 1024-token cap (the capability protocol)
  restore_vision.py       fold the 333 visual tensors back into a COPY of the
                          finetuned checkpoint (physical shard-key rewrite;
                          no chat_template.jinja; MTP stays dropped)
  make_probe_images.py    the 10 synthetic probes + ground truth (writes
                          vision_probe/probes.jsonl + images/)
  backend_probe.py        probe the live llama-server backend (OpenAI API) with
                          the same scorer
  qwen4_eval_gen.sh       Propaganda_Eval completion generation (pilot protocol)
  qwen4_eval_gen_acc3.sh  ... on the 180-prompt stratified subset
  qwen4_eval_gen_full_acc3.sh  ... on the full 803
  run_grade.py            judge wrapper: reads the OpenRouter key from a protected
                          file into os.environ at runtime (the key can never
                          appear in shell command text), then runpy's judge/grade.py
  run_judge_reruns.sh     orchestrates the extra grading passes (judge variability)
  judge_reruns_summary.py aggregates the re-pass grades (mean ± SD, agreement)
  judge/                  Nous Research reference grader, verbatim
                          (grade.py, score.py, JUDGE_PROMPT.md — rubric v3)
  data/
    items.jsonl           the 803 Propaganda_Eval prompts (derived from the
                          public dataset)
    items_subset.jsonl    the 180-prompt stratified held-out subset (seed 42)
  vision_probe/
    probes.jsonl          probe definitions + exact ground truth (runtime input
                          for vision_probe.py; regenerable via make_probe_images.py)

patches/
  actgra-qwen4.patch      our +38/−1 modification to upstream pocketrl/actgra.py:
                          `exclude` regex patterns (frozen experts/gates/indexer)
                          and `extra_anchors` (the PLE detached anchor — without
                          it the PLE-fed Linears never carry gradient and step()
                          aborts). Verified to exactly represent worktree-vs-HEAD
                          of the PocketRL checkout (git apply --check --reverse).
```

## Paper result → script map

| Result (paper) | Produced by |
|---|---|
| Main parity (Table 2, §4.1) | `qwen4_eval_gen_full_acc3.sh` → `run_grade.py` (+ `judge/`) |
| Judge variability, 3 passes (Table 3, §4.2) | `run_judge_reruns.sh` + `judge_reruns_summary.py` |
| Subset gating (§3.7, §4.6) | `data/items_subset.jsonl` + `qwen4_eval_gen_acc3.sh` |
| Loss–behavior dissociation (§4.3) | `qwen4_train.sh` → `metrics.jsonl` |
| GPQA regression (Table 5, §4.7) | `qwen4_gpqa.sh` (off) + `qwen4_gpqa_thinking.sh` (on) + `rescore_gpqa.py` (v2 ruler) |
| MMMU cap sweep (Table 6, §4.8) | `qwen4_mmmu.sh` (96) + `qwen4_mmmu_1024.sh` (1024) |
| Vision restore + probes (§4.8) | `restore_vision.py` + `make_probe_images.py` + `vision_probe.py` + `backend_probe.py` |
| Text-only conversion (§3.1) | `convert_qwen4_text.py` |

## Dependencies

- **Python 3.11 conda env** (host: `pocketrl`): torch 2.6.0+cu124,
  transformers 5.26.0, triton 3.2.0, datasets, pillow, xgrammar
  (+ apache-tvm-ffi), torchvision 0.21.0 installed `--no-deps` (torch untouched).
- **PocketRL** (Apache-2.0, `github.com/dualverse-ai/pocketrl`) at commit
  `82ffdcc` **plus** `patches/actgra-qwen4.patch`, then `pip install -e`.
  `arete_sft.py` is the only file that imports the package
  (`from pocketrl.actgra import ActGRA`); every eval script is standalone.
- **GPUs**: 2× 48 GiB Ada. The 38 GiB bf16 PLE table stays on host RAM;
  **never** put fp32 master params + Adam state on host RAM for models of this
  size (global-OOM risk).
- **Judge key / HF token**: live in protected files outside any repo
  (`~/.config/arete_judge_key`, `~/.config/gpqa_hf_token`); the scripts read
  them at runtime and reference them by path only.

## Paths

The scripts are byte-faithful copies of what ran on the original host: they
default to `/home/user/...` paths (the pocketrl checkout, model dirs, key
files). Point them at your own layout via the variables at the top of each
script (or edit the defaults) before running.

## Excluded on purpose

- GPQA items (gated dataset — `gpqa_fetch.py` regenerates for users with access).
- MMMU items/images (regenerable via `mmmu_fetch.py`, and large).
- All run artifacts (`runs/`, `mmmu/runs/`, probe results).
- `make_original_merged.py` (superseded — a merged PLE key collides with
  transformers' shard-concat WeightConverter; the release loads the original
  as shipped).

## Reproduce (order)

1. `convert_qwen4_text.py` — build the text-only base dir.
2. `qwen4_smoke.sh` — 20-step harness verification.
3. `qwen4_train.sh` — the training run (checkpoints at 1 ep + final).
4. Evals: `qwen4_eval_gen_*.sh` → `run_grade.py`; `qwen4_gpqa*.sh`;
   `restore_vision.py` → `qwen4_mmmu*.sh` / `vision_probe.py`.
   Each runner resumes from its output jsonl (banked items are never redone).

## License & attribution

- This repository's own code: **Apache-2.0** (see `LICENSE`).
- `eval/data/items*.jsonl` and `eval/judge/` (grade.py, score.py,
  JUDGE_PROMPT.md) derive from **NousResearch/Propaganda_Eval** — MIT License,
  © Nous Research — redistributed with attribution.
- `patches/actgra-qwen4.patch` derives from **PocketRL** (Apache-2.0,
  © DualverseAI) at commit `82ffdcc`.
- Base model: **Qwen/Qwen4-35B-A3B** (Apache-2.0). Training data:
  **NousResearch/arete-data-pairs** (not redistributed here).
