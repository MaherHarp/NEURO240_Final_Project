#!/usr/bin/env python3
"""The deliberate interruption-and-resume test (charter §4, acceptance criterion AC-08).

Run before the full study, and again after any change to the store, the runner or the cache key:

    .venv/bin/python scripts/interruption_test.py

Uses the mock backend, so it costs no device time and asserts on identity rather than on plausible
similarity: the resumed run must reproduce the uninterrupted run's response ids AND their content
exactly, with no duplicates, and must not redo work that was already durable.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from fcons.config import ExperimentConfig, ModelConfig, TaskConfig  # noqa: E402
from fcons.mock import MockBackend  # noqa: E402
from fcons.runner import run_experiment, runs_dir  # noqa: E402
from fcons.store import RunStore  # noqa: E402

CFG = ExperimentConfig(
    "interrupt-test",
    task=TaskConfig(n_problems=24),
    model=ModelConfig(),
    conditions=("ordinary", "inject_wrong"),
    capture_activations=True,
)
N_PROBLEMS = 4
ABORT_AFTER_CALLS = 57  # lands inside a wave-round, not on a wave boundary


#: Run ids are scoped by the experiment config hash so that changing the protocol (which changes the
#: hash) starts a fresh pair of runs instead of colliding with the previous pair in the manifest.
_TAG = CFG.hash[:8]
UNINTERRUPTED = f"mock_uninterrupted_{_TAG}"
INTERRUPTED = f"mock_interrupted_{_TAG}"


def fingerprint(run_id: str):
    st = RunStore.open(runs_dir(ROOT), run_id, create=False)
    try:
        rows = sorted(
            (
                r.response_uid,
                hashlib.blake2b(
                    (r.prompt_text + "\x1f" + r.raw_output + "\x1f" + str(r.answer_state)).encode(),
                    digest_size=8,
                ).hexdigest(),
            )
            for r in st.iter_responses()
        )
        trajs = sorted((t.problem_uid, t.condition, t.sampling_seed) for t in st.iter_trajectories())
    finally:
        st.close()
    return rows, trajs


class _Aborting(MockBackend):
    def __init__(self, fail_after: int):
        super().__init__()
        self.n = 0
        self.fail_after = fail_after

    def generate(self, prompts, seed, capture: bool = False):
        self.n += len(prompts)
        if self.n > self.fail_after:
            raise KeyboardInterrupt("simulated process kill mid-wave-round")
        return super().generate(prompts, seed, capture)


def _run(run_id: str, backend) -> None:
    run_experiment(
        CFG,
        root=ROOT,
        run_id=run_id,
        generate_fn=backend.generate,
        capture_activations=True,
        model_identity=backend.identity,
        decode_hash=backend.decode_hash,
        splits=["train"],
        limit_problems=N_PROBLEMS,
        progress=lambda s: None,
    )


def main() -> int:
    for rid in (UNINTERRUPTED, INTERRUPTED):
        shutil.rmtree(os.path.join(ROOT, "runs", rid), ignore_errors=True)

    _run(UNINTERRUPTED, MockBackend())
    ref, traj_ref = fingerprint(UNINTERRUPTED)

    ab = _Aborting(ABORT_AFTER_CALLS)
    try:
        _run(INTERRUPTED, ab)
        print("FAIL: the simulated interruption never fired")
        return 1
    except KeyboardInterrupt:
        pass
    mid, _ = fingerprint(INTERRUPTED)

    _run(INTERRUPTED, MockBackend())
    got, traj_got = fingerprint(INTERRUPTED)

    uids = [u for u, _ in got]
    checks = {
        "partial work existed before resume": len(mid) > 0,
        "no duplicate response ids": len(uids) == len(set(uids)),
        "resumed response ids identical": [u for u, _ in ref] == uids,
        "resumed response content identical": ref == got,
        "all trajectories completed": traj_ref == traj_got,
        "preserved work was not discarded": set(u for u, _ in mid).issubset(set(uids)),
    }
    width = max(len(k) for k in checks)
    for k, v in checks.items():
        print(f"  {k:<{width}} : {'PASS' if v else 'FAIL'}")
    print(f"\n  uninterrupted={len(ref)} responses, partial={len(mid)}, resumed={len(got)}")
    ok = all(checks.values())
    print("\nRESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
