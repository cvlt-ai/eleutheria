#!/usr/bin/env python
"""Run the 10 vision probes against the LIVE llama-server backend -- the
original multimodal Qwen4-35B-A3B (Q8_K_XL GGUF + mmproj) -- as the paired
baseline for the finetuned probe run.

Same probes, same scorer (imported from vision_probe: single source of truth
for scoring rules), OpenAI-compatible API, temperature 0.
"""
import base64
import json
import time
import urllib.request
from pathlib import Path

from vision_probe import score  # single source of truth for scoring rules

PROBES = Path("/home/user/pocketrl/vision_probe/probes.jsonl")
OUT = Path("/home/user/pocketrl/vision_probe/backend_probe_results.jsonl")
BASE = "http://127.0.0.1:10000"


def main():
    with urllib.request.urlopen(f"{BASE}/v1/models", timeout=10) as r:
        model = json.load(r)["models"][0]["name"]
    print(f"[backend] model: {model}")
    probes = [json.loads(l) for l in PROBES.open()]
    results = []
    for pr in probes:
        img_b64 = base64.b64encode(Path(pr["image"]).read_bytes()).decode()
        body = {
            "model": model,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}},
                {"type": "text", "text": pr["question"]},
            ]}],
            "temperature": 0,
            "max_tokens": 256,
        }
        req = urllib.request.Request(
            f"{BASE}/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"})
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=300) as r:
            resp = json.load(r)
        text = (resp["choices"][0]["message"].get("content") or "").strip()
        passed = score(text, pr)
        results.append({"id": pr["id"], "response": text, "pass": passed,
                        "ground_truth": pr.get("ground_truth")})
        print(f"[backend] {pr['id']:14s} {'PASS' if passed else 'FAIL'} "
              f"({time.time() - t0:.1f}s) | {text[:80]!r}", flush=True)
    npass = sum(1 for r in results if r["pass"])
    print(f"\n[backend] {npass}/{len(results)} passed")
    with OUT.open("w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    print(f"[backend] results -> {OUT}")


if __name__ == "__main__":
    main()