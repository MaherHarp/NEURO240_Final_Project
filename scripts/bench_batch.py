#!/usr/bin/env python3
"""Measure generation throughput against batch size on this machine.

The runner currently answers one round of six agents per model call. Batching several PROBLEMS'
rounds together is the same thing at larger scale — each agent still has its own separate context,
and charter section 1 explicitly allows "batch or sequence the six contexts". The only cost is that
the per-batch sampling seed then covers a larger batch, which is already a documented reproducibility
caveat (fcons.model). This script decides whether the refactor is worth it.
"""
from __future__ import annotations

import json
import os
import statistics
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from fcons.config import ModelConfig, ProtocolConfig, TaskConfig  # noqa: E402
from fcons.model import FrozenModel  # noqa: E402
from fcons.prompts import render_prompt  # noqa: E402
from fcons.records import Message  # noqa: E402
from fcons.task import bind_protocol, generate_problem_set  # noqa: E402

SIZES = [6, 12, 18, 24, 36]


def main() -> int:
    proto = ProtocolConfig()
    problems, _ = generate_problem_set(TaskConfig(task_version="bench-v1", n_problems=60))
    problems = bind_protocol(problems, proto.evidence_round)
    pool = [p for p in problems if not p.is_control]

    # realistic late-round prompts: own history + a full round of peer reports
    prompts: list[str] = []
    for p in pool:
        hist = [Message(p.agent_ids[0], r, p.label_of(r % 2), 70.0, "earlier reasoning here")
                for r in range(4)]
        recv = [Message(a, 3, p.label_of(i % 2), 65.0 + i, "weighed the readings as given")
                for i, a in enumerate(p.agent_ids[1:])]
        for a in p.agent_ids:
            own = [Message(a, r, p.label_of(r % 2), 70.0, "earlier reasoning here") for r in range(4)]
            prompts.append(
                render_prompt(p, a, 4, condition="ordinary", own_history=own, received=recv,
                              max_explanation_words=proto.max_explanation_words,
                              response_format=proto.response_format,
                              peer_history_rounds=proto.peer_history_rounds)
            )
        if len(prompts) >= max(SIZES) * 2:
            break

    fm = FrozenModel(ModelConfig())
    ident = fm.load()
    print(f"loaded {ident.model_id}@{ident.revision[:8]}; peak after load "
          f"{fm.peak_memory_gb():.2f} GiB\n")

    # warm up the Metal kernel cache for each shape family once, uncounted
    fm.generate(prompts[:6], seed=1, max_new_tokens=8)

    print(f"{'batch':>6}{'wall_s':>9}{'s/call':>9}{'calls/min':>11}{'speedup':>9}{'peakGiB':>9}")
    rows = []
    base = None
    for n in SIZES:
        sel = prompts[:n]
        t0 = time.perf_counter()
        fm.generate(sel, seed=99)
        wall = time.perf_counter() - t0
        per = wall / n
        if base is None:
            base = per
        rows.append(dict(batch=n, wall_s=round(wall, 2), s_per_call=round(per, 3),
                         calls_per_min=round(60 / per, 1), speedup=round(base / per, 2),
                         peak_gib=round(fm.peak_memory_gb(), 2)))
        r = rows[-1]
        print(f"{n:>6}{r['wall_s']:>9.2f}{r['s_per_call']:>9.3f}{r['calls_per_min']:>11.1f}"
              f"{r['speedup']:>9.2f}{r['peak_gib']:>9.2f}")

    best = min(rows, key=lambda r: r["s_per_call"])
    print(f"\nbest batch size: {best['batch']} at {best['s_per_call']:.3f} s/call "
          f"({best['speedup']:.2f}x over batch {SIZES[0]})")
    print(f"total device seconds used by this benchmark: {fm.device_seconds:.1f} "
          f"({fm.device_seconds / 3600:.4f} device-hours)")
    with open(os.path.join(ROOT, "docs", "bench_batch.json"), "w") as f:
        json.dump({"rows": rows, "prompt_tokens_mean": None, "device_seconds": fm.device_seconds},
                  f, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
