#!/usr/bin/env python3
"""Recompute the recorded device-hour spend from the raw response records.

The manifest's budget counter is a charter §4 control, so it must reflect what actually ran. A
process killed mid-run can leave the counter stale (its last sync predates its final work) or leave
a run marked "running" forever. This recomputes the spend from the immutable per-response
``device_seconds`` — the only record of what the GPU actually did — and reports the difference
before writing anything.

    python3 scripts/reconcile_budget.py            # report only
    python3 scripts/reconcile_budget.py --apply    # write the reconciled values
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(ROOT, "runs")


def run_dirs() -> list[tuple[str, str, bool]]:
    out = []
    for base, is_mock in ((RUNS, False), (os.path.join(RUNS, "_mock"), True)):
        if not os.path.isdir(base):
            continue
        for name in sorted(os.listdir(base)):
            d = os.path.join(base, name)
            if os.path.isfile(os.path.join(d, "responses.jsonl")):
                out.append((name, d, is_mock))
    return out


def measured(d: str) -> tuple[float, int, int]:
    secs = 0.0
    n = n_inj = 0
    with open(os.path.join(d, "responses.jsonl"), encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                break  # torn tail; everything before it is what really happened
            secs += float(r.get("device_seconds") or 0.0)
            n += 1
            n_inj += 1 if r.get("is_injected") else 0
    return secs, n, n_inj


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()

    mp = os.path.join(RUNS, "manifest.json")
    with open(mp, encoding="utf-8") as f:
        man = json.load(f)
    entries = {e["run_id"]: e for e in man.get("runs", [])}

    total_real = 0.0
    print(f"{'run':<28}{'mock':>6}{'responses':>11}{'injected':>9}{'measured_h':>12}{'recorded_h':>12}{'status':>13}")
    rows = []
    for name, d, is_mock in run_dirs():
        secs, n, n_inj = measured(d)
        e = entries.get(name, {})
        rec = float(e.get("device_hours") or 0.0)
        print(f"{name:<28}{str(is_mock):>6}{n:>11}{n_inj:>9}{secs / 3600:>12.4f}{rec:>12.4f}"
              f"{str(e.get('status')):>13}")
        rows.append((name, is_mock, secs, e))
        if not is_mock:
            total_real += secs

    spent = float(man["budget"].get("spent_device_hours") or 0.0)
    print(f"\nmeasured real-model spend : {total_real / 3600:.4f} device-hours")
    print(f"manifest budget.spent     : {spent:.4f} device-hours")
    print(f"difference                : {total_real / 3600 - spent:+.4f}")
    print(f"ceiling                   : {man['budget']['ceiling_device_hours']}")

    if not args.apply:
        print("\n(report only — pass --apply to write)")
        return 0

    for name, is_mock, secs, e in rows:
        if not e:
            continue
        e["device_hours"] = round(secs / 3600, 6)
        e["is_mock"] = is_mock
        if e.get("status") == "running":
            # no process holds this run any more; it was killed or the session ended
            e["status"] = "interrupted"
    man["budget"]["spent_device_hours"] = round(total_real / 3600, 6)
    man["budget"]["reconciled_from_responses_utc"] = __import__("datetime").datetime.now(
        __import__("datetime").timezone.utc
    ).isoformat(timespec="seconds")
    tmp = mp + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(man, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, mp)
    print("\nwritten.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
