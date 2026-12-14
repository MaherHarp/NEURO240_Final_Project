#!/usr/bin/env python3
"""Measure SUSTAINED throughput under the real experimental workload.

The pilot's per-call device time rose from 0.61 s to 3.50 s inside one process, while a short
benchmark with 32 new tokens and no capture stayed flat at ~0.75 s. This script reproduces the pilot
workload exactly — 24 contexts, ~600-token prompts, max_new_tokens=96, activation capture on — for
long enough to tell a transient from a trend, and then pauses and re-measures. Recovery after a pause
points at thermal throttling; no recovery points at something that accumulates in the process.

Budget matters here: this is real device time, so it is deliberately short and its cost is recorded.
"""
from __future__ import annotations

import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from fcons.config import ModelConfig, ProtocolConfig, TaskConfig  # noqa: E402
from fcons.model import FrozenModel  # noqa: E402
from fcons.prompts import render_prompt  # noqa: E402
from fcons.records import Message  # noqa: E402
from fcons.task import bind_protocol, generate_problem_set  # noqa: E402

N_ITERS = int(sys.argv[1]) if len(sys.argv) > 1 else 20
PAUSE_S = int(sys.argv[2]) if len(sys.argv) > 2 else 90


def main() -> int:
    proto = ProtocolConfig()
    problems, _ = generate_problem_set(TaskConfig(task_version="sustained", n_problems=80))
    problems = bind_protocol(problems, proto.evidence_round)
    pool = [p for p in problems if not p.is_control]

    def prompts_for(i: int) -> list[str]:
        p = pool[i % len(pool)]
        recv = [
            Message(a, 3, p.label_of(j % 2), 65.0 + j, "weighed the readings as given " + "x" * (i % 7))
            for j, a in enumerate(p.agent_ids[1:])
        ]
        out = []
        for _ in range(4):  # 4 problems x 6 agents = the wave size the runner uses
            for a in p.agent_ids:
                own = [Message(a, r, p.label_of(r % 2), 70.0, "earlier reasoning") for r in range(4)]
                out.append(
                    render_prompt(p, a, 4, condition="ordinary", own_history=own, received=recv,
                                  max_explanation_words=proto.max_explanation_words,
                                  response_format=proto.response_format,
                                  peer_history_rounds=proto.peer_history_rounds)
                )
        return out[:24]

    fm = FrozenModel(ModelConfig())
    fm.load()
    print(f"loaded; peak after load {fm.peak_memory_gb():.2f} GiB", flush=True)
    fm.generate(prompts_for(0), seed=1, max_new_tokens=8)  # warm up, uncounted

    rows = []
    print(f"{'iter':>5}{'s/call':>9}{'allocGiB':>10}{'cum_min':>9}", flush=True)
    t_start = time.perf_counter()
    for i in range(N_ITERS):
        pr = prompts_for(i)
        t0 = time.perf_counter()
        fm.generate(pr, seed=100 + i, capture=True)
        dt = (time.perf_counter() - t0) / len(pr)
        rows.append({"phase": "sustained", "iter": i, "s_per_call": round(dt, 4),
                     "alloc_gib": round(fm.peak_memory_gb(), 2)})
        print(f"{i:>5}{dt:>9.3f}{fm.peak_memory_gb():>10.2f}{(time.perf_counter() - t_start) / 60:>9.1f}",
              flush=True)

    print(f"\n--- pausing {PAUSE_S}s (GPU idle) ---", flush=True)
    time.sleep(PAUSE_S)
    print("--- after the pause, same workload ---", flush=True)
    for i in range(4):
        pr = prompts_for(i)
        t0 = time.perf_counter()
        fm.generate(pr, seed=200 + i, capture=True)
        dt = (time.perf_counter() - t0) / len(pr)
        rows.append({"phase": "after_pause", "iter": i, "s_per_call": round(dt, 4),
                     "alloc_gib": round(fm.peak_memory_gb(), 2)})
        print(f"{i:>5}{dt:>9.3f}{fm.peak_memory_gb():>10.2f}", flush=True)

    first = sum(r["s_per_call"] for r in rows[:3]) / 3
    last = sum(r["s_per_call"] for r in rows[N_ITERS - 3:N_ITERS]) / 3
    after = sum(r["s_per_call"] for r in rows[N_ITERS:]) / max(len(rows) - N_ITERS, 1)
    print(f"\nfirst 3 iters   : {first:.3f} s/call")
    print(f"last 3 sustained: {last:.3f} s/call   ({last / first:.2f}x)")
    print(f"after pause     : {after:.3f} s/call   ({after / first:.2f}x)")
    print(f"VERDICT: {'thermal throttling (recovers after idle)' if after < 0.75 * last else 'accumulates in-process (no recovery)'}")
    print(f"device seconds used: {fm.device_seconds:.1f} ({fm.device_seconds / 3600:.4f} device-hours)")
    with open(os.path.join(ROOT, "docs", "bench_sustained.json"), "w") as f:
        json.dump({"rows": rows, "first": first, "last": last, "after_pause": after,
                   "device_seconds": fm.device_seconds}, f, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
