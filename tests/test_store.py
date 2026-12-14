"""Durability and idempotence tests for the run store (charter §10).

Each test here targets a failure that would actually destroy experimental work or misreport it: a
crash in the middle of a whole-file write, a ``kill -9`` in the middle of an append, a retry that
silently rewrites a recorded output, two writers on one log, a run that inherits results produced
under a different configuration, a manifest edit that drops the budget, a device-second counted
twice against the charter §4 ceiling, a hidden state handed to the runner, and a mock fixture
filed as experimental data. Nothing here restates the implementation's shape.

Every fixture writes into ``tmp_path``; the real ``runs/`` directory is never touched.
"""
from __future__ import annotations

import dataclasses
import json
import os
import socket
import stat
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from fcons import store as store_mod
from fcons.config import ExperimentConfig, TaskConfig, config_hash
from fcons.records import RECORD_SCHEMA_VERSION, AgentResponse, CacheKey, Trajectory
from fcons.store import (
    BudgetExceededError,
    ConfigMismatchError,
    ImmutableRecordError,
    ManifestWriter,
    RunStore,
    StoreError,
    StoreLockError,
)
from fcons.task import Problem

RUN_ID = "test-run"


# ------------------------------------------------------------------------------------- fixtures
def make_config(experiment_id: str = "store-test", n_problems: int = 4) -> ExperimentConfig:
    return ExperimentConfig(
        experiment_id=experiment_id,
        task=TaskConfig(n_problems=n_problems),
        conditions=("ordinary",),
        capture_activations=False,
    )


def make_key(
    *,
    problem_uid: str = "v1-0000abcd-00000",
    condition: str = "ordinary",
    agent_id: str = "A1",
    round_idx: int = 0,
    sampling_seed: int = 0,
    call_kind: str = "round",
    prompt: str = "mock prompt",
    branch_id: str = "",
) -> CacheKey:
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
        sampling_seed=sampling_seed,
        agent_id=agent_id,
        round_idx=round_idx,
        call_kind=call_kind,
        prompt_hash=config_hash(prompt),
        branch_id=branch_id,
    )


def make_response(
    key: CacheKey,
    *,
    run_id: str = RUN_ID,
    raw_output: str = "ANSWER: TYPE-K\nCONFIDENCE: 0.8\nWHY: mock",
    device_seconds: float = 0.25,
    created_utc: str = "2026-09-15T00:00:00.000000Z",
) -> AgentResponse:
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
        prompt_text="mock prompt",
        prompt_hash=key.prompt_hash,
        n_prompt_tokens=11,
        prompt_token_ids_sha="sha-0",
        pre_answer_token_index=10,
        model_id=key.model_id,
        model_revision=key.model_revision,
        decode_hash=key.decode_hash,
        seed_used=key.sampling_seed,
        raw_output=raw_output,
        n_output_tokens=9,
        finish_reason="stop",
        parsed_ok=True,
        parse_error=None,
        answer_label="TYPE-K",
        answer_state=0,
        confidence=0.8,
        explanation="mock",
        device_seconds=device_seconds,
    )


def make_trajectory(
    *,
    problem_uid: str = "v1-0000abcd-00000",
    condition: str = "ordinary",
    sampling_seed: int = 0,
    branch_id: str = "",
    n_model_calls: int = 3,
    device_seconds: float = 0.75,
) -> Trajectory:
    return Trajectory(
        problem_uid=problem_uid,
        condition=condition,
        sampling_seed=sampling_seed,
        split="train",
        branch_id=branch_id,
        rounds=[{"round_idx": 0, "answers": {"A1": 0}}],
        complete=True,
        device_seconds=device_seconds,
        n_model_calls=n_model_calls,
        n_repair_calls=0,
    )


@pytest.fixture()
def root(tmp_path):
    """A private ``runs/`` root. Charter §10 forbids real outputs in a temp dir; tests are not."""
    d = tmp_path / "runs"
    d.mkdir()
    return d


# --------------------------------------------------------------------------- whole-file atomicity
def test_whole_file_write_is_atomic_across_a_crash_mid_write(root, monkeypatch):
    """A crash inside a checkpoint write must leave the previous checkpoint readable.

    This is the failure that would otherwise silently erase a resume cursor: the new content is
    half on disk, the old content is gone, and the run cannot say what it had finished.
    """
    store = RunStore.open(root, RUN_ID, config=make_config(), create=True)
    store.set_checkpoint(cursor="problem-0007/round-3", total_cells=12)
    good_bytes = store.checkpoint_path.read_bytes()

    real_write_all = store_mod._write_all

    def torn_write(fd: int, data: bytes) -> None:
        real_write_all(fd, data[: len(data) // 2])
        raise RuntimeError("simulated kill -9 halfway through the write")

    monkeypatch.setattr(store_mod, "_write_all", torn_write)
    with pytest.raises(RuntimeError):
        store.set_checkpoint(cursor="problem-0099/round-9")
    monkeypatch.undo()

    assert store.checkpoint_path.read_bytes() == good_bytes
    assert not list(root.rglob("*.tmp")), "a torn temp file would be mistaken for a real artifact"
    store.close()

    with RunStore.open(root, RUN_ID, config=make_config()) as reopened:
        assert reopened.get_checkpoint()["cursor"] == "problem-0007/round-3"
        assert reopened.get_checkpoint()["total_cells"] == 12


# ------------------------------------------------------------------------------- append durability
@pytest.mark.parametrize(
    "garbage",
    [
        pytest.param(b'{"response_uid": "torn", "run_id": "test-ru', id="no-trailing-newline"),
        pytest.param(b'{"response_uid": "torn", "run_i\n', id="newline-but-unparseable"),
        pytest.param(b"\x00\x01\xff\xfe", id="binary-garbage"),
    ],
)
def test_torn_final_line_is_repaired_and_earlier_records_survive(root, garbage):
    """A ``kill -9`` during an append may tear the last line; everything before it is intact."""
    keys = [make_key(agent_id=f"A{i + 1}") for i in range(3)]
    with RunStore.open(root, RUN_ID, config=make_config(), create=True) as store:
        for k in keys:
            assert store.append_response(make_response(k)) is True
        good_size = store.responses_path.stat().st_size
        device_seconds = store.stats()["device_seconds"]

    with open(root / RUN_ID / "responses.jsonl", "ab") as fh:
        fh.write(garbage)

    with RunStore.open(root, RUN_ID, config=make_config()) as store:
        assert store.responses_path.stat().st_size == good_size
        assert [k.uid for k in keys] == [r.response_uid for r in store.iter_responses()]
        for k in keys:
            assert store.has_response(k)
            assert store.get_response(k).raw_output.startswith("ANSWER: TYPE-K")
        assert store.stats()["n_log_repairs"] == 1
        repair = store.meta()["log_repairs"][0]
        assert repair["file"] == "responses.jsonl"
        assert repair["kept_records"] == 3
        assert repair["discarded_bytes"] == len(garbage)
        # The device-second total is meta-resident, so a torn tail cannot corrupt the accounting.
        assert store.stats()["device_seconds"] == pytest.approx(device_seconds)

        # The log is usable again: the next append lands after the repaired tail.
        fresh = make_key(agent_id="A4")
        assert store.append_response(make_response(fresh)) is True
        assert store.get_response(fresh).response_uid == fresh.uid
    assert len((root / RUN_ID / "responses.jsonl").read_bytes().splitlines()) == 4


def test_appended_response_is_durable_before_the_call_returns(root, monkeypatch):
    """The record must be *fsync'd* when ``append_response`` returns, not at close time.

    Reading the line back through a second descriptor proves only that it left the process; the
    page cache would satisfy that check while a power loss still lost the record. So the test
    watches ``os.fsync`` itself and requires that the response log's own inode was among the files
    forced to disk before the call returned.
    """
    key = make_key()
    store = RunStore.open(root, RUN_ID, config=make_config(), create=True)

    real_fsync = os.fsync
    synced_inodes: list[int] = []

    def recording_fsync(fd: int) -> None:
        synced_inodes.append(os.fstat(fd).st_ino)
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", recording_fsync)
    assert store.append_response(make_response(key)) is True
    monkeypatch.undo()

    log = root / RUN_ID / "responses.jsonl"
    assert log.stat().st_ino in synced_inodes, "a kill -9 after the call could lose the response"

    # And the bytes really are the record, readable through a separate descriptor.
    on_disk = [json.loads(line) for line in log.read_text().splitlines()]
    assert [r["response_uid"] for r in on_disk] == [key.uid]
    store.close()


def test_iterating_responses_does_not_read_the_whole_log(root, monkeypatch):
    """``iter_responses`` streams. A finished run's log is the largest file in the project."""
    with RunStore.open(root, RUN_ID, config=make_config(), create=True) as store:
        for i in range(6):
            store.append_response(make_response(make_key(agent_id=f"A{i}")))

        decoded: list[bytes] = []
        real_decode = store_mod._decode_record

        def counting_decode(raw: bytes):
            decoded.append(raw)
            return real_decode(raw)

        monkeypatch.setattr(store_mod, "_decode_record", counting_decode)
        first = next(store.iter_responses())
        assert len(decoded) == 1, "the whole log was materialized to yield one record"
        assert first.response_uid == make_key(agent_id="A0").uid


# ----------------------------------------------------------------------------------- idempotence
def test_identical_reappend_is_a_noop_and_conflicting_reappend_raises(root):
    """A benign retry must not duplicate; a changed output under the same uid must not be hidden."""
    key = make_key()
    with RunStore.open(root, RUN_ID, config=make_config(), create=True) as store:
        assert store.append_response(make_response(key)) is True
        seconds_after_first = store.stats()["device_seconds"]

        # Identical content, later wall clock and slightly different measured time: a benign retry.
        retry = make_response(
            key, created_utc="2026-09-16T12:00:00.000000Z", device_seconds=0.31
        )
        assert store.append_response(retry) is False
        assert store.stats()["n_responses"] == 1
        assert store.stats()["device_seconds"] == pytest.approx(seconds_after_first)

        with pytest.raises(ImmutableRecordError):
            store.append_response(make_response(key, raw_output="ANSWER: TYPE-M"))

        assert store.stats()["n_responses"] == 1
        assert store.get_response(key).raw_output == (
            "ANSWER: TYPE-K\nCONFIDENCE: 0.8\nWHY: mock"
        )
    lines = (root / RUN_ID / "responses.jsonl").read_text().splitlines()
    assert len(lines) == 1


def test_append_response_refuses_a_record_that_is_not_what_it_claims(root):
    """The uid must be derivable from the cache key it ships with, and belong to this run.

    Every idempotence decision in the store - has this work been done, is this a benign retry, is
    this a conflicting rewrite - compares uids. A uid that is not its own cache key's uid makes all
    of those comparisons meaningless, and nothing else in the pipeline checks it (charter §10).
    """
    key = make_key()
    with RunStore.open(root, RUN_ID, config=make_config(), create=True) as store:
        forged = dataclasses.replace(
            make_response(key), cache_key=make_key(agent_id="A9").as_dict()
        )
        with pytest.raises(StoreError) as excinfo:
            store.append_response(forged)
        assert "cache key" in str(excinfo.value)

        with pytest.raises(StoreError):
            store.append_response(make_response(key, run_id="some-other-run"))

        assert store.stats()["n_responses"] == 0
        assert not store.responses_path.exists()


def test_measured_device_time_is_counted_once_however_it_was_reported(root):
    """Attributed and unattributed seconds are disjoint; the budget is their sum.

    The caller that writes responses *and* reports a trajectory total used to add both into one
    field, so every measured second was billed twice against the charter §4 ceiling. The two
    accumulators have different names and different writers precisely so that cannot recur.
    """
    n = 4
    with RunStore.open(root, RUN_ID, config=make_config(), create=True) as store:
        for i in range(n):
            assert store.append_response(
                make_response(make_key(agent_id=f"A{i}"), device_seconds=1.0)
            ) is True
        store.add_unattributed_device_seconds(5.0)  # e.g. loading the weights onto the device

        s = store.stats()
        assert s["device_seconds_attributed"] == pytest.approx(float(n))
        assert s["device_seconds_unattributed"] == pytest.approx(5.0)
        assert s["device_seconds"] == pytest.approx(n + 5.0)

    # The manifest agrees, and reopening does not re-report what it already reported.
    spent = ManifestWriter(root).read()["budget"]["spent_device_hours"]
    assert spent == pytest.approx((n + 5.0) / 3600.0)
    with RunStore.open(root, RUN_ID, config=make_config()) as store:
        assert store.stats()["device_seconds"] == pytest.approx(n + 5.0)
    assert ManifestWriter(root).read()["budget"]["spent_device_hours"] == pytest.approx(spent)


def test_a_conflicting_trajectory_raises_and_the_recorded_one_survives(root):
    """A completed trajectory is immutable; only its measured cost may differ on a retry."""
    traj = make_trajectory()
    with RunStore.open(root, RUN_ID, config=make_config(), create=True) as store:
        assert store.append_trajectory(traj) is True
        # A retry after a crash re-measures the device time; that is not a content change.
        assert store.append_trajectory(dataclasses.replace(traj, device_seconds=0.91)) is False
        with pytest.raises(ImmutableRecordError):
            store.append_trajectory(dataclasses.replace(traj, n_model_calls=99))
        recorded = list(store.iter_trajectories())
        assert len(recorded) == 1
        assert recorded[0].n_model_calls == traj.n_model_calls
    assert len((root / RUN_ID / "trajectories.jsonl").read_text().splitlines()) == 1


def test_has_trajectory_discriminates_on_branch_id(root):
    """An intervention branch is different work, not a finished cell (charter §9)."""
    base = make_trajectory()
    branch = make_trajectory(branch_id="policy-A", n_model_calls=4)
    with RunStore.open(root, RUN_ID, config=make_config(), create=True) as store:
        assert store.append_trajectory(base) is True
        assert store.has_trajectory(base.problem_uid, base.condition, base.sampling_seed) is True
        assert (
            store.has_trajectory(base.problem_uid, base.condition, base.sampling_seed, "policy-A")
            is False
        )

        assert store.append_trajectory(branch) is True
        assert (
            store.has_trajectory(base.problem_uid, base.condition, base.sampling_seed, "policy-A")
            is True
        )
        assert (
            store.has_trajectory(base.problem_uid, base.condition, base.sampling_seed, "policy-B")
            is False
        )
        assert len(list(store.iter_trajectories())) == 2


def test_reopen_rebuilds_the_index_from_the_log_alone(root):
    keys = [make_key(problem_uid=f"v1-0000abcd-{i:05d}") for i in range(5)]
    with RunStore.open(root, RUN_ID, config=make_config(), create=True) as store:
        for k in keys:
            store.append_response(make_response(k))
    with RunStore.open(root, RUN_ID, config=make_config()) as store:
        assert all(store.has_response(k) for k in keys)
        assert not store.has_response(make_key(problem_uid="v1-0000abcd-99999"))
        # Re-running already-finished work is a no-op, so nothing is recomputed on resume.
        assert [store.append_response(make_response(k)) for k in keys] == [False] * 5


def test_problem_set_is_write_once(root):
    from fcons.task import generate_problem_set

    cfg = make_config()
    problems, truths = generate_problem_set(cfg.task)
    with RunStore.open(root, RUN_ID, config=cfg, create=True) as store:
        store.write_problems(problems, truths)
        store.write_problems(problems, truths)  # idempotent
        loaded = store.load_problems()
        assert [p.problem_uid for p in loaded] == [p.problem_uid for p in problems]
        assert loaded[0] == problems[0]
        assert store.load_truth() == truths
        assert store.stats()["n_problems"] == len(problems)

        other, other_truths = generate_problem_set(TaskConfig(n_problems=4, generation_seed=1))
        with pytest.raises(ImmutableRecordError):
            store.write_problems(other, other_truths)


def test_load_problems_neither_returns_nor_reads_the_hidden_state(root, monkeypatch):
    """Charter §5: the only way to get the problems must not also hand over the answers.

    A ``load_problems`` that returned the truth map made every caller on the runner's path a
    holder of the hidden state, and no amount of discipline downstream can undo that. The test
    watches every file the call opens and then removes ``truth.jsonl`` outright: the problems must
    still load, which is only possible if the hidden state was never on that path.
    """
    from fcons.task import generate_problem_set

    cfg = make_config()
    problems, truths = generate_problem_set(cfg.task)
    with RunStore.open(root, RUN_ID, config=cfg, create=True) as store:
        store.write_problems(problems, truths)

        opened: list[str] = []
        real_open = open

        def recording_open(file, *args, **kwargs):
            opened.append(str(file))
            return real_open(file, *args, **kwargs)

        # A module-level name shadows the builtin inside store.py for the duration of the call.
        monkeypatch.setattr(store_mod, "open", recording_open, raising=False)
        loaded = store.load_problems()
        monkeypatch.undo()

        assert isinstance(loaded, list) and all(isinstance(p, Problem) for p in loaded)
        assert str(store.problems_path) in opened
        assert str(store.truth_path) not in opened

        store.truth_path.rename(store.run_dir / "truth.moved")
        assert [p.problem_uid for p in store.load_problems()] == [p.problem_uid for p in problems]
        with pytest.raises(StoreError):
            store.load_truth()  # the evaluator, and only the evaluator, notices it is gone
        (store.run_dir / "truth.moved").rename(store.truth_path)
        assert store.load_truth() == truths


def test_a_damaged_problem_set_is_detected_on_read_and_rewritten_not_trusted(root):
    """The recorded hash is checked against the bytes, not accepted as proof they are intact."""
    from fcons.task import generate_problem_set

    cfg = make_config()
    problems, truths = generate_problem_set(cfg.task)
    with RunStore.open(root, RUN_ID, config=cfg, create=True) as store:
        store.write_problems(problems, truths)
        intact = store.problems_path.read_bytes()

        lines = intact.splitlines(keepends=True)
        store.problems_path.write_bytes(b"".join(lines[:-1]))
        with pytest.raises(StoreError):
            store.load_problems()

        # Re-writing the identical set repairs the file instead of returning early on the hash.
        store.write_problems(problems, truths)
        assert store.problems_path.read_bytes() == intact
        assert [p.problem_uid for p in store.load_problems()] == [p.problem_uid for p in problems]

        # The same guard protects the evaluator's side.
        store.truth_path.write_bytes(store.truth_path.read_bytes()[:-20])
        with pytest.raises(StoreError):
            store.load_truth()


# ----------------------------------------------------------------------------------- single writer
def _dead_pid() -> int:
    """A pid that has certainly exited and been reaped, so ``kill(pid, 0)`` fails."""
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    return proc.pid


def test_second_open_raises_while_the_first_writer_is_live(root):
    with RunStore.open(root, RUN_ID, config=make_config(), create=True) as store:
        with pytest.raises(StoreLockError) as excinfo:
            RunStore.open(root, RUN_ID, config=make_config())
        assert str(os.getpid()) in str(excinfo.value)
        # The live writer is unaffected by the refused attempt.
        assert store.append_response(make_response(make_key())) is True
    # Once released, the run reopens normally.
    with RunStore.open(root, RUN_ID, config=make_config()) as store:
        assert store.stats()["n_responses"] == 1


def test_stale_lock_is_reclaimed_and_the_reclamation_is_recorded(root):
    with RunStore.open(root, RUN_ID, config=make_config(), create=True) as store:
        lock_path = store.lock_path
    dead = _dead_pid()
    lock_path.write_text(
        json.dumps(
            {
                "pid": dead,
                "hostname": socket.gethostname(),
                "started_utc": "2026-09-15T00:00:00.000000Z",
                "argv": "fcons.run",
            }
        )
    )
    with RunStore.open(root, RUN_ID, config=make_config()) as store:
        reclamations = store.meta()["lock_reclamations"]
        assert len(reclamations) == 1
        assert reclamations[0]["pid"] == dead
        assert reclamations[0]["reason"] == "pid no longer alive"
        assert store.stats()["n_lock_reclamations"] == 1
    # The record survives in meta.json, so a died-mid-run writer is visible later.
    assert len(json.loads((root / RUN_ID / "meta.json").read_text())["lock_reclamations"]) == 1


def test_lock_from_another_host_is_respected(root):
    """Liveness cannot be checked remotely, so a foreign lock must never be reclaimed."""
    with RunStore.open(root, RUN_ID, config=make_config(), create=True) as store:
        lock_path = store.lock_path
    lock_path.write_text(
        json.dumps(
            {
                "pid": 12345,
                "hostname": socket.gethostname() + "-elsewhere",
                "started_utc": "2026-09-15T00:00:00.000000Z",
                "argv": "fcons.run",
            }
        )
    )
    with pytest.raises(StoreLockError):
        RunStore.open(root, RUN_ID, config=make_config())


def test_an_empty_lock_file_is_refused_instead_of_being_reclaimed(root):
    """The empty-lock window is how a second writer stole a live run log and duplicated a uid.

    ``O_CREAT|O_EXCL`` followed by a separate write leaves the lock momentarily empty. An empty
    lock used to be classified "unreadable" and reclaimed, so a second writer deleted a *live*
    writer's lock, took its own, and appended into the same ``responses.jsonl``. This reproduces
    that state directly: with a live writer holding the run, the lock is blanked and a second open
    must still be refused.
    """
    live = RunStore.open(root, RUN_ID, config=make_config(), create=True)
    try:
        key = make_key()
        assert live.append_response(make_response(key)) is True
        live.lock_path.write_bytes(b"")  # the window the old creation sequence opened

        with pytest.raises(StoreLockError) as excinfo:
            RunStore.open(root, RUN_ID, config=make_config())
        assert "remove it by hand" in str(excinfo.value)
        assert live.lock_path.exists(), "the refused writer deleted a lock it does not hold"

        # The live writer is untouched and its log has no second copy of the record.
        assert live.append_response(make_response(key)) is False
        lines = live.responses_path.read_text().splitlines()
        assert [json.loads(line)["response_uid"] for line in lines] == [key.uid]
    finally:
        live.close()


def test_the_writer_lock_is_never_published_in_a_half_written_state(root, monkeypatch):
    """A lock only becomes visible once its payload is complete, which is why linking is used."""
    observed: list[tuple[bool, dict]] = []
    real_link = os.link

    def watching_link(src, dst, **kwargs):
        observed.append((Path(dst).exists(), json.loads(Path(src).read_text())))
        return real_link(src, dst, **kwargs)

    monkeypatch.setattr(os, "link", watching_link)
    with RunStore.open(root, RUN_ID, config=make_config(), create=True) as store:
        assert store.lock_path.exists()
    monkeypatch.undo()

    assert observed, "no lock was created through the linking path"
    for already_there, payload in observed:
        assert not already_there, "the lock name existed before the payload was linked into place"
        assert payload["pid"] == os.getpid()
        assert payload["hostname"] == socket.gethostname()


def test_a_lock_holding_a_foreign_payload_is_refused_not_reclaimed(root):
    """Something that is not one of our lock files is never assumed to be a dead writer's."""
    with RunStore.open(root, RUN_ID, config=make_config(), create=True) as store:
        lock_path = store.lock_path
    lock_path.write_text(json.dumps({"note": "an editor's swap file, or a half-written payload"}))
    with pytest.raises(StoreLockError):
        RunStore.open(root, RUN_ID, config=make_config())
    assert lock_path.exists()


# --------------------------------------------------------------------------- mock data separation
def test_mock_runs_are_quarantined_on_disk_and_flagged_in_the_manifest(root):
    """Charter §10: fixtures must be visibly separate from experimental data.

    Separation by placement, not by naming discipline: a ``mock_`` run cannot be written into the
    experimental tree even if a caller asks for it, and its manifest entry says what it is.
    """
    mock_id = "mock_fixture"
    with RunStore.open(root, mock_id, config=make_config(), create=True) as store:
        assert store.run_dir == root / "_mock" / mock_id
        assert store.is_mock is True
        store.append_response(make_response(make_key(), run_id=mock_id))
    assert not (root / mock_id).exists(), "a fixture was written into the experimental tree"
    assert (root / "_mock" / mock_id / "responses.jsonl").exists()

    with RunStore.open(root, RUN_ID, config=make_config(), create=True) as store:
        assert store.run_dir == root / RUN_ID
        assert store.is_mock is False

    entries = {e["run_id"]: e for e in ManifestWriter(root).read()["runs"]}
    assert entries[mock_id]["is_mock"] is True
    assert entries[mock_id]["output_dir"].replace(os.sep, "/").endswith("runs/_mock/" + mock_id)
    assert entries[RUN_ID]["is_mock"] is False


# ------------------------------------------------------------------------------- config identity
def test_opening_an_existing_run_with_a_different_config_raises(root):
    with RunStore.open(root, RUN_ID, config=make_config(), create=True) as store:
        store.append_response(make_response(make_key()))
        stored_hash = store.config_hash

    changed = ExperimentConfig(
        experiment_id="store-test",
        task=TaskConfig(n_problems=4),
        conditions=("ordinary",),
        capture_activations=True,  # a different configuration
    )
    assert changed.hash != stored_hash
    with pytest.raises(ConfigMismatchError):
        RunStore.open(root, RUN_ID, config=changed)
    with pytest.raises(ConfigMismatchError):
        RunStore.open(root, RUN_ID, config=changed, create=True)
    # The refused attempt must not have taken or leaked the writer lock.
    assert not (root / RUN_ID / ".writer.lock").exists()
    with RunStore.open(root, RUN_ID, config=make_config()) as store:
        assert store.stats()["n_responses"] == 1


def test_config_and_hashes_are_recorded_in_meta(root):
    cfg = make_config()
    with RunStore.open(root, RUN_ID, config=cfg, create=True) as store:
        meta = store.meta()
    assert meta["config_hash"] == cfg.hash
    assert meta["config_hashes"]["task"] == cfg.task.hash
    assert meta["config_hashes"]["protocol"] == cfg.protocol.hash
    assert meta["config_hashes"]["model"] == cfg.model.hash
    # The full configuration is stored, not just its hash, so a run stays interpretable alone.
    assert meta["config"]["experiment_id"] == cfg.experiment_id
    assert meta["config"]["task"]["n_problems"] == 4


# ------------------------------------------------------------------------------------- manifest
REAL_MANIFEST_KEYS = {
    "schema_version",
    "project",
    "created_utc",
    "updated_utc",
    "notes",
    "budget",
    "frozen",
    "runs",
}


def _seed_manifest(root) -> dict:
    """A manifest with the real project's key set, plus a key this code has never heard of."""
    doc = {
        "schema_version": 1,
        "project": "recovering-from-false-consensus",
        "created_utc": "2026-09-15T00:00:00Z",
        "updated_utc": "2026-09-15T00:00:00Z",
        "notes": "Single writer: fcons.store.",
        "budget": {
            "ceiling_device_hours": 24.0,
            "pilot_ceiling_device_hours": 1.0,
            "spent_device_hours": 2.5,
            "reserved_for_final_eval_device_hours": 6.0,
            "definition": "see DECISIONS.md D-002",
        },
        "frozen": {
            "protocol_hash": "abc",
            "model_revision": "deadbeef",
            "config_hashes": {"task": "1234"},
            "frozen_at_utc": "2026-09-15T00:00:00Z",
        },
        "runs": [{"run_id": "earlier-run", "config_hash": "old", "status": "complete"}],
        "a_key_added_later_by_hand": {"keep": "me"},
    }
    (root / "manifest.json").write_text(json.dumps(doc, indent=2))
    return doc


def test_manifest_update_preserves_every_existing_key_and_the_budget(root):
    before = _seed_manifest(root)
    manifest = ManifestWriter(root, create=False)

    manifest.register_run("new-run", "hash-1", "runs/new-run", "running", total_cells=30)
    manifest.update_run("new-run", completed_cells=7, status="running")
    manifest.add_device_hours(0.5)

    after = manifest.read()
    assert set(after) == set(before)
    assert after["a_key_added_later_by_hand"] == {"keep": "me"}
    assert after["frozen"] == before["frozen"]
    assert after["project"] == before["project"]
    assert after["created_utc"] == before["created_utc"]
    assert after["updated_utc"] != before["updated_utc"]
    assert set(after["budget"]) == set(before["budget"])
    assert after["budget"]["spent_device_hours"] == pytest.approx(3.0)
    assert after["budget"]["ceiling_device_hours"] == 24.0

    # The pre-existing run entry survives untouched alongside the new one.
    ids = [r["run_id"] for r in after["runs"]]
    assert ids == ["earlier-run", "new-run"]
    assert after["runs"][0] == before["runs"][0]
    new_entry = after["runs"][1]
    assert (new_entry["total_cells"], new_entry["completed_cells"]) == (30, 7)


def test_a_manifest_that_appears_before_the_lock_is_taken_is_not_overwritten(root, monkeypatch):
    """``runs/manifest.json`` is hand-authored project state; seeding a skeleton over it is fatal.

    The existence check and the write used to sit on opposite sides of the lock, so a manifest
    created in between - by the other process the lock exists for - was replaced by an empty
    skeleton, discarding the budget, the frozen hashes and every recorded run.
    """
    real_acquire = store_mod._acquire_lock

    def acquire_after_someone_else_created_the_manifest(path, **kwargs):
        if path.name == ".manifest.lock" and not (root / "manifest.json").exists():
            _seed_manifest(root)
        return real_acquire(path, **kwargs)

    monkeypatch.setattr(store_mod, "_acquire_lock", acquire_after_someone_else_created_the_manifest)
    manifest = ManifestWriter(root)  # create=True: the manifest did not exist when we looked
    monkeypatch.undo()

    after = manifest.read()
    assert after["budget"]["spent_device_hours"] == pytest.approx(2.5)
    assert after["budget"]["definition"] == "see DECISIONS.md D-002"
    assert after["frozen"]["protocol_hash"] == "abc"
    assert after["a_key_added_later_by_hand"] == {"keep": "me"}
    assert [r["run_id"] for r in after["runs"]] == ["earlier-run"]
    assert after["created_utc"] == "2026-09-15T00:00:00Z"


def test_register_run_is_idempotent_but_refuses_a_different_config_hash(root):
    _seed_manifest(root)
    manifest = ManifestWriter(root, create=False)
    manifest.register_run("r", "hash-1", "runs/r", "running", total_cells=5)
    manifest.register_run("r", "hash-1", "runs/r", "running", total_cells=5)
    assert len([e for e in manifest.read()["runs"] if e["run_id"] == "r"]) == 1
    with pytest.raises(ConfigMismatchError):
        manifest.register_run("r", "hash-2", "runs/r", "running", total_cells=5)
    with pytest.raises(KeyError):
        manifest.update_run("never-registered", status="complete")


def test_budget_ceiling_is_never_silently_raised(root):
    _seed_manifest(root)
    manifest = ManifestWriter(root, create=False)
    assert manifest.budget_remaining() == pytest.approx(21.5)
    manifest.assert_within_budget(21.0)
    with pytest.raises(BudgetExceededError):
        manifest.assert_within_budget(21.6)

    # Real overspend is still recorded honestly - hiding it would make docs/BUDGET.md wrong -
    # but the ceiling stays where the charter put it.
    manifest.add_device_hours(22.0)
    assert manifest.budget_remaining() < 0
    assert manifest.read()["budget"]["ceiling_device_hours"] == 24.0
    with pytest.raises(BudgetExceededError):
        manifest.assert_within_budget(0.1)


def test_run_store_reports_device_seconds_to_the_manifest_exactly_once(root):
    _seed_manifest(root)
    with RunStore.open(root, RUN_ID, config=make_config(), create=True) as store:
        store.append_response(make_response(make_key(agent_id="A1"), device_seconds=1800.0))
        store.append_response(make_response(make_key(agent_id="A2"), device_seconds=1800.0))
        store.sync_manifest()
        store.sync_manifest()  # a repeated flush must add nothing
    spent = ManifestWriter(root).read()["budget"]["spent_device_hours"]
    assert spent == pytest.approx(2.5 + 1.0)
    # Reopening must not re-report the seconds it already reported.
    with RunStore.open(root, RUN_ID, config=make_config()) as store:
        assert store.stats()["device_seconds"] == pytest.approx(3600.0)
    assert ManifestWriter(root).read()["budget"]["spent_device_hours"] == pytest.approx(3.5)


@pytest.mark.parametrize("die", ["before_the_manifest_write", "after_the_manifest_write"])
def test_a_sync_interrupted_at_either_side_is_counted_exactly_once(root, monkeypatch, die):
    """A crash inside the two-step sync must neither lose the seconds nor count them twice.

    Advancing the durable cursor before the manifest write loses a delta; advancing it after
    repeats one. The sequence number is what makes the replay safe, so both crash points are
    exercised against the same expected budget.
    """
    _seed_manifest(root)
    store = RunStore.open(root, RUN_ID, config=make_config(), create=True)
    store.append_response(make_response(make_key(), device_seconds=3600.0))

    real_apply = ManifestWriter.apply_run_device_seconds

    def apply_then_die(self, run_id, *, seq, seconds):
        if die == "after_the_manifest_write":
            real_apply(self, run_id, seq=seq, seconds=seconds)
        raise RuntimeError("the session ended inside sync_manifest")

    monkeypatch.setattr(ManifestWriter, "apply_run_device_seconds", apply_then_die)
    with pytest.raises(RuntimeError):
        store.sync_manifest()
    monkeypatch.undo()

    # The intent survived the crash, so the next open knows there is something outstanding.
    crashed_meta = json.loads((root / RUN_ID / "meta.json").read_text())
    assert crashed_meta["manifest_sync_pending"]["device_seconds"] == pytest.approx(3600.0)

    # kill -9: the lock is left behind pointing at a pid that no longer exists.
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

    with RunStore.open(root, RUN_ID, config=make_config()) as resumed:
        assert resumed.stats()["device_seconds"] == pytest.approx(3600.0)
        assert resumed.meta()["manifest_sync_pending"] is None
    assert ManifestWriter(root).read()["budget"]["spent_device_hours"] == pytest.approx(3.5)

    # And a further open adds nothing at all.
    with RunStore.open(root, RUN_ID, config=make_config()):
        pass
    assert ManifestWriter(root).read()["budget"]["spent_device_hours"] == pytest.approx(3.5)


# ------------------------------------------------------------------------------- schema migration
def test_a_version_1_run_keeps_its_measured_seconds_and_a_newer_one_is_refused(root):
    """The accounting split must not silently lose - or invent - a second of recorded spend."""
    with RunStore.open(root, RUN_ID, config=make_config(), create=True):
        pass
    meta_path = root / RUN_ID / "meta.json"
    current = json.loads(meta_path.read_text())
    legacy = {
        k: v
        for k, v in current.items()
        if k
        not in {
            "device_seconds_attributed",
            "device_seconds_unattributed",
            "manifest_sync_seq",
            "manifest_sync_pending",
            "is_mock",
        }
    }
    legacy["store_schema_version"] = 1
    legacy["device_seconds"] = 120.0
    meta_path.write_text(json.dumps(legacy, indent=2))

    with RunStore.open(root, RUN_ID, config=make_config()) as store:
        s = store.stats()
        assert s["device_seconds"] == pytest.approx(120.0)
        # Nothing on disk says how the old total was split, so all of it is unattributed.
        assert s["device_seconds_unattributed"] == pytest.approx(120.0)
        assert s["device_seconds_attributed"] == 0.0
    assert ManifestWriter(root).read()["budget"]["spent_device_hours"] == pytest.approx(
        120.0 / 3600.0
    )

    future = json.loads(meta_path.read_text())
    future["store_schema_version"] = 999
    meta_path.write_text(json.dumps(future, indent=2))
    with pytest.raises(StoreError):
        RunStore.open(root, RUN_ID, config=make_config())
    assert not (root / RUN_ID / ".writer.lock").exists(), "the refused open kept the writer lock"


# ---------------------------------------------------------------------------------- file modes
def test_persistent_json_files_are_not_owner_only(root):
    """``mkstemp`` makes 0600 files; a manifest nobody else can read is an accident."""
    with RunStore.open(root, RUN_ID, config=make_config(), create=True) as store:
        store.set_checkpoint(total_cells=1)
        store.append_response(make_response(make_key()))
    for path in (
        root / "manifest.json",
        root / RUN_ID / "meta.json",
        root / RUN_ID / "checkpoint.json",
    ):
        assert stat.S_IMODE(path.stat().st_mode) == 0o644, path


# ----------------------------------------------------------------------------------- activations
def test_activations_round_trip_exactly(root):
    arrays = {
        "layer_12": np.linspace(-1, 1, 24, dtype=np.float32).reshape(2, 3, 4),
        "layer_20": (np.arange(6, dtype=np.float16) / 7.0),
        "token_index": np.array([37], dtype=np.int64),
        "mask": np.array([True, False, True]),
    }
    key = "v1-0000abcd-00007/ordinary/A3/r2"  # deliberately not a legal filename
    with RunStore.open(root, RUN_ID, config=make_config(), create=True) as store:
        path = store.save_activation(key, arrays)
        assert path.endswith(".npz")
        assert store.has_activation(key)
        loaded = store.load_activation(key)

    assert set(loaded) == set(arrays)
    for name, expected in arrays.items():
        got = loaded[name]
        assert got.dtype == expected.dtype, name
        assert got.shape == expected.shape, name
        assert np.array_equal(got, expected), name

    # Activations live under the git-ignored subdirectory, keyed deterministically. The written
    # file must actually be inside it - ``open`` creates the directory whether or not anything is
    # ever saved there, so the directory existing proves nothing.
    activations_dir = root / RUN_ID / "activations"
    written = sorted(activations_dir.glob("*.npz"))
    assert [Path(path)] == written
    assert Path(path).parent == activations_dir
    assert not [p for p in (root / RUN_ID).glob("*.npz")], "an activation escaped the subdirectory"
    with np.load(written[0]) as z:
        assert np.array_equal(z["mask"], arrays["mask"])

    with RunStore.open(root, RUN_ID, config=make_config()) as store:
        assert np.array_equal(store.load_activation(key)["mask"], arrays["mask"])


# ----------------------------------------------------------------------------------- misc guards
def test_writing_to_a_closed_store_raises(root):
    store = RunStore.open(root, RUN_ID, config=make_config(), create=True)
    store.close()
    store.close()  # idempotent: safe in a finally block
    with pytest.raises(StoreLockError):
        store.append_response(make_response(make_key()))


def test_opening_a_missing_run_without_create_raises(root):
    with pytest.raises(FileNotFoundError):
        RunStore.open(root, "never-created", config=make_config())
    with pytest.raises(ValueError):
        RunStore.open(root, "no-config", create=True)
