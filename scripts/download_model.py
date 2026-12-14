#!/usr/bin/env python3
"""Download the pinned frozen model into the project's git-ignored hf_cache/.

Checks free disk BEFORE starting (charter: disk is the binding hardware constraint, D-003) and
refuses to start if the download could not complete.
"""
from __future__ import annotations

import os
import shutil
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HF_HOME = os.path.join(ROOT, "hf_cache")
os.environ["HF_HOME"] = HF_HOME

from fcons.model import PINNED_REVISIONS  # noqa: E402

MODEL = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen3-4B"
#: measured repo sizes in GiB from lit/evidence/qwen3_model_card.md §4 and §5
SIZES_GIB = {
    "Qwen/Qwen3-4B": 7.507,
    "Qwen/Qwen3-1.7B": 3.799,
    "Qwen/Qwen3-0.6B": 1.415,
    "Qwen/Qwen3-4B-Instruct-2507": 7.507,
}
HEADROOM_GIB = 1.5  # keep this much free for activations, logs and the OS

need = SIZES_GIB.get(MODEL)
if need is None:
    sys.exit(f"unknown model {MODEL!r}; add its measured size to SIZES_GIB first")
free = shutil.disk_usage(ROOT).free / 1024**3
print(f"model      : {MODEL}")
print(f"revision   : {PINNED_REVISIONS[MODEL]}")
print(f"destination: {HF_HOME}")
print(f"need       : {need:.3f} GiB + {HEADROOM_GIB} GiB headroom")
print(f"free       : {free:.3f} GiB")
if free < need + HEADROOM_GIB:
    sys.exit(
        f"REFUSING: only {free:.2f} GiB free, need {need + HEADROOM_GIB:.2f} GiB. "
        "Free disk or choose a smaller pinned model (see DECISIONS.md D-003)."
    )

from huggingface_hub import snapshot_download  # noqa: E402

path = snapshot_download(
    MODEL,
    revision=PINNED_REVISIONS[MODEL],
    allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "tokenizer*", "*.jinja", "LICENSE"],
)
print(f"\nDONE -> {path}")
print(f"free after : {shutil.disk_usage(ROOT).free / 1024**3:.3f} GiB")
tot = sum(
    os.path.getsize(os.path.join(dp, f))
    for dp, _, fs in os.walk(HF_HOME)
    for f in fs
    if not os.path.islink(os.path.join(dp, f))
)
print(f"cache size : {tot / 1024**3:.3f} GiB")
