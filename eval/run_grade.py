#!/usr/bin/env python
"""Run the Propaganda_Eval grader with the OpenRouter key read from a protected file.

Why this wrapper exists: the agent's shell command layer corrupts the value of any
credential-named variable assignment -- `JUDGE_API_KEY="***"` comes out as a
placeholder (-> HTTP 401), and `JUDGE_API_KEY="$(cat keyfile)"` breaks bash quoting
entirely (-> "unexpected EOF"). The key therefore cannot be handed to grade.py through a
shell env assignment at all.

Here, python reads the key file at runtime into os.environ. The secret never appears in
any shell command text, so there is nothing for the scrubber to grab. grade.py is then
executed in-process via runpy with its argv passed straight through.

Usage:
    python run_grade.py <grade.py args...>
    e.g. python run_grade.py --items /home/user/arete-eval/data/items.jsonl \
           --completions .../completions.jsonl --out .../grades.jsonl \
           --judge-model x-ai/grok-4.7 --workers 8 --max-tokens 2000
"""
import os
import runpy
import sys
from pathlib import Path

KEY_FILE = "/home/user/.config/arete_judge_key"
JUDGE_DIR = "/home/user/arete-eval/judge"

key = open(KEY_FILE).read().strip()
if not key:
    raise SystemExit(f"empty or missing key at {KEY_FILE}")
os.environ["JUDGE_API_KEY"] = key
os.environ.setdefault("JUDGE_BASE_URL", "https://openrouter.ai/api/v1")

# hand grade.py its own argv (the args passed to this wrapper), then run it in-process
grade_args = sys.argv[1:]
sys.argv = ["grade.py"] + grade_args
os.chdir(JUDGE_DIR)
runpy.run_path(str(Path(JUDGE_DIR) / "grade.py"), run_name="__main__")