"""The deliberate interruption-and-resume test (charter §4, §10; acceptance criterion AC-08).

The charter requires one deliberate interruption-and-resume test before the full study, and states
the pass conditions: *no duplicated response IDs, unfinished work continues correctly, and the
final output matches an uninterrupted run within documented reproducibility limits.*

Method
------
A mock driver runs a miniature experiment (problems x conditions x seeds x rounds x agents) twice
against two private store roots:

1. **Reference run** - to completion, recording every response uid and the scientific content of
   every record, read field by field rather than through the store's own hashing helper.
2. **Interrupted run** - the *same* driver, aborted mid-round, then hard-killed: a torn final line
   is appended to ``responses.jsonl`` and the writer lock is rewritten to a dead pid, exactly as a
   ``kill -9`` would leave the run directory. The store is then reopened and the same driver is
   re-entered with no special resume argument.

The generator is a pure function of the cache key (charter §10: mock backends are allowed for
software tests only). That is what lets the two runs be compared byte-for-byte on content: it
isolates the property under test - the store's bookkeeping - from model sampling noise. The
per-response ``created_utc`` deliberately differs between the two runs, which is also what proves
the idempotence check ignores wall-clock metadata but not scientific content.

Everything is written under ``tmp_path``; the real ``runs/`` directory is never touched.
"""
from __future__ import annotations

import json
import socket
import subprocess
import sys

import numpy as np
import pytest

from fcons.config import ExperimentConfig, TaskConfig, config_hash
from fcons.records import (
    RECORD_SCHEMA_VERSION,
    AgentResponse,
    CacheKey,
    Message,
    RoundRecord,
    Trajectory,
)
from fcons.rng import derive_seed
from fcons.store import ManifestWriter, RunStore

#: The fields that make a response a scientific record. The comparison between the two runs is
#: made from these values directly rather than from the store's own content hash: importing the
#: implementation's hashing helper to build both sides of an equality check means a hashing bug
#: that ignores a field cancels out, and the test would pass on two genuinely different runs.
#: ``created_utc`` and ``device_seconds`` are excluded because they are measurement metadata and
#: are *expected* to differ - which is what proves the idempotence check ignores the wall clock.
RESPONSE_FIELDS = (
    "response_uid", "run_id", "problem_uid", "condition", "sampling_seed", "agent_id",
    "round_idx", "call_kind", "branch_id", "cache_key", "prompt_text", "prompt_hash",
    "n_prompt_tokens", "prompt_token_ids_sha", "pre_answer_token_index", "model_id",
    "model_revision", "decode_hash", "seed_used", "raw_output", "n_output_tokens",
    "finish_reason", "parsed_ok", "parse_error", "answer_label", "answer_state", "confidence",
    "explanation", "is_injected", "injection_variant", "repair_attempted", "activation_key",
)
TRAJECTORY_FIELDS = (
    "problem_uid", "condition", "sampling_seed", "split", "branch_id", "rounds", "complete",
    "n_model_calls", "n_repair_calls", "intervention",
)

# A miniature grid: small enough to be a fast CPU test, large enough that an abort can land in the
# middle of a round of a middle trajectory with finished and unfinished work on both sides.
PROBLEM_UIDS = tuple(f"v1-resume00-{i:05d}" for i in range(4))
CONDITIONS = ("ordinary", "inject_wrong")
SAMPLING_SEEDS = (0,)
AGENT_IDS = ("A1", "A2", "A3")
N_ROUNDS = 3
EVIDENCE_ROUND = 2
LABELS = ("TYPE-K", "TYPE-M")

CELLS = len(PROBLEM_UIDS) * len(CONDITIONS) * len(SAMPLING_SEEDS)
CALLS_PER_CELL = N_ROUNDS * len(AGENT_IDS)
TOTAL_CALLS = CELLS * CALLS_PER_CELL
#: 14 calls in: the second cell, second round, second agent - a partial round inside a partial cell.
ABORT_AFTER = 14

RUN_ID = "resume-demo"


class Interrupted(RuntimeError):
    """Stands in for the session ending: a kill, a lost SSH connection, a compaction."""


def make_config() -> ExperimentConfig:
    return ExperimentConfig(
        experiment_id="resume-test",
        task=TaskConfig(n_problems=len(PROBLEM_UIDS)),
        conditions=CONDITIONS,
        sampling_seeds=SAMPLING_SEEDS,
        capture_activations=False,
    )


# ----------------------------------------------------------------------------- mock model backend
def cache_key(
    problem_uid: str, condition: str, seed: int, agent_id: str, round_idx: int
) -> CacheKey:
    prompt = render_prompt(problem_uid, condition, agent_id, round_idx)
    return CacheKey(
        schema_version=RECORD_SCHEMA_VERSION,
        model_id="mock/deterministic",
        model_revision="rev-0",
        tokenizer_revision="tok-0",
        decode_hash="decode-0",
        protocol_hash="proto-0",
        task_config_hash="task-0",
        problem_uid=problem_uid,
        condition=condition,
        sampling_seed=seed,
        agent_id=agent_id,
        round_idx=round_idx,
        call_kind="round",
        prompt_hash=config_hash(prompt),
        branch_id="",
    )


def render_prompt(problem_uid: str, condition: str, agent_id: str, round_idx: int) -> str:
    return f"[{condition}] {problem_uid} agent={agent_id} round={round_idx}"


def mock_generate(run_id: str, key: CacheKey, created_utc: str) -> AgentResponse:
    """A stand-in for one model call: a pure, deterministic function of the cache key.

    Charter §10 allows a mock backend for software tests only. Nothing here is a scientific result;
    its only job is to be reproducible so that the store's behaviour is the sole variable.
    """
    gen = np.random.default_rng(derive_seed("mock-response", key.uid))
    state = int(gen.integers(2))
    confidence = round(0.5 + 0.5 * float(gen.random()), 4)
    device_seconds = round(0.010 + 0.005 * float(gen.random()), 6)
    prompt = render_prompt(key.problem_uid, key.condition, key.agent_id, key.round_idx)
    raw = f"ANSWER: {LABELS[state]}\nCONFIDENCE: {confidence}\nWHY: mock reason {key.uid[:6]}"
    return AgentResponse(
        response_uid=key.uid,
        run_id=run_id,
        created_utc=created_utc,
        problem_uid=key.problem_uid,
        condition=key.condition,
        sampling_seed=key.sampling_seed,
        agent_id=key.agent_id,
        round_idx=key.round_idx,
        call_kind=key.call_kind,
        branch_id=key.branch_id,
        cache_key=key.as_dict(),
        prompt_text=prompt,
        prompt_hash=key.prompt_hash,
        n_prompt_tokens=len(prompt.split()),
        prompt_token_ids_sha=config_hash(prompt, length=32),
        pre_answer_token_index=len(prompt.split()) - 1,
        model_id=key.model_id,
        model_revision=key.model_revision,
        decode_hash=key.decode_hash,
        seed_used=derive_seed("mock-sample", key.uid) % (2**31),
        raw_output=raw,
        n_output_tokens=len(raw.split()),
        finish_reason="stop",
        parsed_ok=True,
        parse_error=None,
        answer_label=LABELS[state],
        answer_state=state,
        confidence=confidence,
        explanation=f"mock reason {key.uid[:6]}",
        device_seconds=device_seconds,
    )


# ------------------------------------------------------------------------------------- the driver
def drive(store: RunStore, *, abort_after: int | None = None) -> int:
    """Run (or continue) the miniature experiment. Returns the number of model calls *made*.

    The resume logic is the same code path as the first attempt: before doing any work, ask the
    store whether that work's verified output already exists (charter §10). There is no separate
    "resume mode" to get wrong.
    """
    made = 0
    store.set_checkpoint(total_cells=CELLS)
    for problem_uid in PROBLEM_UIDS:
        for condition in CONDITIONS:
            for seed in SAMPLING_SEEDS:
                if store.has_trajectory(problem_uid, condition, seed):
                    continue  # this cell is finished; do not touch it again
                rounds: list[dict] = []
                cell_device_seconds = 0.0
                n_calls = 0
                for round_idx in range(N_ROUNDS):
                    answers: dict[str, int | None] = {}
                    confidences: dict[str, float | None] = {}
                    messages: list[dict] = []
                    for agent_id in AGENT_IDS:
                        key = cache_key(problem_uid, condition, seed, agent_id, round_idx)
                        response = store.get_response(key)
                        if response is None:
                            response = mock_generate(store.run_id, key, _now())
                            assert store.append_response(response) is True
                            made += 1
                            store.set_checkpoint(
                                in_flight={
                                    "problem_uid": problem_uid,
                                    "condition": condition,
                                    "sampling_seed": seed,
                                    "round_idx": round_idx,
                                    "agent_id": agent_id,
                                }
                            )
                            if abort_after is not None and made >= abort_after:
                                raise Interrupted(
                                    f"aborted at {problem_uid}/{condition}/r{round_idx}/{agent_id}"
                                )
                        answers[agent_id] = response.answer_state
                        confidences[agent_id] = response.confidence
                        messages.append(
                            Message(
                                from_agent=agent_id,
                                round_idx=round_idx,
                                answer_label=response.answer_label or "",
                                confidence=response.confidence or 0.0,
                                explanation=response.explanation or "",
                            ).as_dict()
                        )
                        cell_device_seconds += response.device_seconds
                        n_calls += 1
                    rounds.append(
                        RoundRecord(
                            problem_uid=problem_uid,
                            condition=condition,
                            sampling_seed=seed,
                            round_idx=round_idx,
                            answers=answers,
                            confidences=confidences,
                            messages=messages,
                            n_parse_failures=0,
                            new_evidence_delivered=(round_idx == EVIDENCE_ROUND),
                        ).as_dict()
                    )
                store.append_trajectory(
                    Trajectory(
                        problem_uid=problem_uid,
                        condition=condition,
                        sampling_seed=seed,
                        split="train",
                        branch_id="",
                        rounds=rounds,
                        complete=True,
                        device_seconds=cell_device_seconds,
                        n_model_calls=n_calls,
                        n_repair_calls=0,
                    )
                )
                store.set_checkpoint(in_flight=None, completed_cells=store.stats()["n_trajectories"])
    store.set_status("complete")
    return made


def _now() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


# --------------------------------------------------------------------------------- crash helpers
def _dead_pid() -> int:
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    return proc.pid


def _simulate_hard_kill(store: RunStore) -> None:
    """Leave the run directory exactly as ``kill -9`` mid-append would leave it.

    ``close`` is deliberately never called: no final flush, no lock release. The torn line is a
    half-written record, and the lock is rewritten to a pid that has exited so that the next writer
    sees a stale lock rather than a live one.
    """
    with open(store.responses_path, "ab") as fh:
        fh.write(b'{"response_uid": "cf01d2", "run_id": "resume-demo", "created_utc": "20')
    store.lock_path.write_text(
        json.dumps(
            {
                "pid": _dead_pid(),
                "hostname": socket.gethostname(),
                "started_utc": "2026-09-15T00:00:00.000000Z",
                "argv": "fcons.run",
            }
        )
    )


def _fingerprint(store: RunStore) -> dict[str, tuple]:
    """uid -> the scientific content of every response, read back off disk."""
    return {
        r.response_uid: tuple(json.dumps(getattr(r, f), sort_keys=True) for f in RESPONSE_FIELDS)
        for r in store.iter_responses()
    }


def _trajectory_fingerprints(store: RunStore) -> dict[tuple, tuple]:
    """(problem, condition, seed) -> the scientific content of that trajectory."""
    return {
        (t.problem_uid, t.condition, t.sampling_seed): tuple(
            json.dumps(getattr(t, f), sort_keys=True) for f in TRAJECTORY_FIELDS
        )
        for t in store.iter_trajectories()
    }


def _raw_uids(store: RunStore) -> list[str]:
    return [
        json.loads(line)["response_uid"]
        for line in store.responses_path.read_text().splitlines()
    ]


# ------------------------------------------------------------------------------------- the test
def test_interrupted_run_resumes_to_the_same_result_as_an_uninterrupted_run(tmp_path):
    cfg = make_config()
    ref_root = tmp_path / "reference" / "runs"
    crash_root = tmp_path / "interrupted" / "runs"
    for d in (ref_root, crash_root):
        d.mkdir(parents=True)

    # ---------------------------------------------------------------- 1. uninterrupted reference
    with RunStore.open(ref_root, RUN_ID, config=cfg, create=True) as ref:
        made_ref = drive(ref)
        ref_uids = _raw_uids(ref)
        ref_fingerprint = _fingerprint(ref)
        ref_stats = ref.stats()
        ref_trajectories = _trajectory_fingerprints(ref)
    assert made_ref == TOTAL_CALLS
    assert ref_stats["n_trajectories"] == CELLS
    assert ref_stats["fraction_complete"] == 1.0

    # ---------------------------------------------------------------- 2. abort mid-round, then die
    crashed = RunStore.open(crash_root, RUN_ID, config=cfg, create=True)
    with pytest.raises(Interrupted):
        drive(crashed, abort_after=ABORT_AFTER)
    partial_uids = _raw_uids(crashed)
    in_flight = crashed.get_checkpoint()["in_flight"]
    assert len(partial_uids) == ABORT_AFTER
    # The abort really did land inside a round of an unfinished cell, not on a tidy boundary: the
    # in-flight cursor names a middle agent of a middle round, and that cell has no trajectory.
    assert in_flight["round_idx"] == 1 and in_flight["agent_id"] == "A2"
    assert crashed.stats()["n_trajectories"] == 1 < CELLS
    _simulate_hard_kill(crashed)

    # ---------------------------------------------------------------- 3. reopen and resume
    with RunStore.open(crash_root, RUN_ID, config=cfg) as resumed:
        recovery = resumed.stats()
        # The torn tail was repaired and the dead writer's lock reclaimed, both on the record.
        assert recovery["n_log_repairs"] == 1
        assert recovery["n_lock_reclamations"] == 1
        # Nothing durable was lost: every response written before the kill is still indexed.
        assert _raw_uids(resumed) == partial_uids
        made_resume = drive(resumed)
        resumed_uids = _raw_uids(resumed)
        resumed_fingerprint = _fingerprint(resumed)
        resumed_stats = resumed.stats()
        resumed_trajectories = _trajectory_fingerprints(resumed)

    # ---- AC-08 (a): no duplicated response IDs
    assert len(resumed_uids) == len(set(resumed_uids)) == TOTAL_CALLS
    assert len(ref_uids) == len(set(ref_uids)) == TOTAL_CALLS

    # ---- AC-08 (b): unfinished work continued instead of restarting
    assert made_resume == TOTAL_CALLS - ABORT_AFTER
    assert made_resume + ABORT_AFTER == made_ref
    # The already-finished prefix is still in its original position and order.
    assert resumed_uids[:ABORT_AFTER] == partial_uids

    # ---- AC-08 (c): the final output is identical to the uninterrupted run
    assert resumed_fingerprint == ref_fingerprint
    assert set(resumed_uids) == set(ref_uids)
    assert resumed_trajectories == ref_trajectories
    assert resumed_stats["n_trajectories"] == ref_stats["n_trajectories"] == CELLS
    assert resumed_stats["fraction_complete"] == 1.0
    assert resumed_stats["status"] == "complete"

    # ---- AC-08 (d): device-second accounting is not double-counted
    assert resumed_stats["device_seconds"] == pytest.approx(ref_stats["device_seconds"])
    ref_budget = ManifestWriter(ref_root).read()["budget"]["spent_device_hours"]
    crash_budget = ManifestWriter(crash_root).read()["budget"]["spent_device_hours"]
    assert crash_budget == pytest.approx(ref_budget)
    assert crash_budget == pytest.approx(resumed_stats["device_seconds"] / 3600.0)
    # The trajectory-level cost accounting also agrees, so a resumed cell is not billed twice.
    assert sum(t.device_seconds for t in _trajectories(crash_root)) == pytest.approx(
        sum(t.device_seconds for t in _trajectories(ref_root))
    )


def _trajectories(root):
    with RunStore.open(root, RUN_ID, config=make_config()) as store:
        return list(store.iter_trajectories())


def test_resuming_a_finished_run_does_no_work(tmp_path):
    """Re-running a completed experiment must cost nothing - the charter's "check first" rule."""
    cfg = make_config()
    root = tmp_path / "runs"
    root.mkdir()
    with RunStore.open(root, RUN_ID, config=cfg, create=True) as store:
        assert drive(store) == TOTAL_CALLS
        before = store.stats()
    with RunStore.open(root, RUN_ID, config=cfg) as store:
        assert drive(store) == 0
        after = store.stats()
    assert after["n_responses"] == before["n_responses"] == TOTAL_CALLS
    assert after["n_trajectories"] == before["n_trajectories"] == CELLS
    assert after["device_seconds"] == pytest.approx(before["device_seconds"])
    assert ManifestWriter(root).read()["budget"]["spent_device_hours"] == pytest.approx(
        before["device_seconds"] / 3600.0
    )


def test_many_interruptions_still_converge_on_the_same_result(tmp_path):
    """A session that dies repeatedly must still land on the uninterrupted result.

    One interruption could pass by luck; a run chopped into six pieces at different points inside
    rounds and cells exercises the index rebuild, the torn-tail repair and the duplicate check
    together, which is where a real multi-day study lives.
    """
    cfg = make_config()
    ref_root = tmp_path / "ref" / "runs"
    chop_root = tmp_path / "chopped" / "runs"
    for d in (ref_root, chop_root):
        d.mkdir(parents=True)

    with RunStore.open(ref_root, RUN_ID, config=cfg, create=True) as ref:
        drive(ref)
        ref_fingerprint = _fingerprint(ref)
        ref_seconds = ref.stats()["device_seconds"]

    total_made = 0
    for budget in (3, 5, 1, 9, 7, 100):
        store = RunStore.open(chop_root, RUN_ID, config=cfg, create=True)
        try:
            total_made += drive(store, abort_after=budget)
        except Interrupted:
            total_made += budget
            _simulate_hard_kill(store)
        else:
            store.close()
            break

    with RunStore.open(chop_root, RUN_ID, config=cfg) as store:
        uids = _raw_uids(store)
        assert len(uids) == len(set(uids)) == TOTAL_CALLS
        assert _fingerprint(store) == ref_fingerprint
        assert store.stats()["device_seconds"] == pytest.approx(ref_seconds)
        assert store.stats()["n_trajectories"] == CELLS
        assert store.stats()["n_log_repairs"] == 5  # one per simulated kill
    # No call was ever repeated, even though the driver re-entered the loop six times.
    assert total_made == TOTAL_CALLS
    assert ManifestWriter(chop_root).read()["budget"]["spent_device_hours"] == pytest.approx(
        ref_seconds / 3600.0
    )
