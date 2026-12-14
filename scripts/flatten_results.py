#!/usr/bin/env python3
"""Print every scalar in the result JSON files as ``file:path = value``.

    python scripts/flatten_results.py [results/main_v1/behavioural.json ...] [--grep PATTERN]

Used to write ``paper/CLAIM_EVIDENCE.md``: each number in the paper is quoted with the exact path this
prints, so a reader can find it with ``grep``. Long per-record lists (``outcomes``,
``intervention_records``) are summarized by length rather than expanded.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SKIP_LISTS = {"outcomes", "intervention_records", "records", "rows"}


def walk(obj, path, out):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in SKIP_LISTS and isinstance(v, list):
                out.append((f"{path}.{k}", f"<list of {len(v)}>"))
            else:
                walk(v, f"{path}.{k}" if path else str(k), out)
    elif isinstance(obj, list):
        if len(obj) <= 12 and all(not isinstance(x, (dict, list)) for x in obj):
            out.append((path, json.dumps(obj)))
        else:
            for i, v in enumerate(obj):
                walk(v, f"{path}[{i}]", out)
    else:
        out.append((path, obj))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--grep", default=None)
    a = ap.parse_args()
    files = a.files or sorted(glob.glob(os.path.join(ROOT, "results", "main_v1", "*.json")))
    pat = re.compile(a.grep) if a.grep else None
    for f in files:
        out: list = []
        walk(json.load(open(f)), "", out)
        name = os.path.relpath(f, ROOT)
        for p, v in out:
            line = f"{name}:{p} = {v}"
            if pat is None or pat.search(line):
                print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
