"""Idempotent, checkpointed, single-writer run store.

This module is what makes charter §4 and §10 operationally true. The charter requires that every
completed model response be saved *immediately*, that partial rounds be checkpointed so a session
interruption cannot erase nearly-finished work, that writes be atomic, that identifiers be stable,
that there be a single writer per run log, and that a task's verified outputs be checked for before
any inference is repeated. None of that is achievable by writing JSON with ``json.dump``; it needs
explicit fsync discipline, torn-tail repair, a content-addressed duplicate check and a lock. Those
four things are the whole point of this file.

Design commitments
------------------
* **Atomic whole-file writes.** ``meta.json``, ``checkpoint.json``, ``problems.jsonl``,
  ``truth.jsonl`` and ``runs/manifest.json`` are written to a temporary file in the *same*
  directory, fsync'd, then ``os.replace``d, and the directory itself is fsync'd. A crash can
  therefore expose the old file or the new file, never a truncated one.
* **Durable line-atomic appends.** ``responses.jsonl`` and ``trajectories.jsonl`` grow by a single
  ``write`` syscall into an ``O_APPEND`` descriptor, fsync'd before the call returns. A ``kill -9``
  immediately after ``append_response`` cannot lose the record. A ``kill -9`` *during* the write
  can leave a torn final line; ``open`` detects that, truncates back to the last complete record,
  and records the repair in ``meta.json`` so it is visible later.
* **Content-addressed idempotence.** A response is identified by ``response_uid`` (derived from the
  ``CacheKey``) and hashed over its scientific content. Re-appending identical content is a benign
  retry and is a silent no-op; re-appending *different* content under the same uid is a bug that
  would corrupt the record, so it raises ``ImmutableRecordError``. This is what lets a resumed run
  re-enter a loop it had already partly executed without either duplicating or overwriting work.
* **A lock that cannot be stolen.** The writer lock is written to a temporary file, fsync'd and
  hard-linked into place, so it is never visible while empty, and a lock file that does not parse
  as a payload is a hard error rather than something to reclaim. The previous
  ``O_CREAT|O_EXCL``-then-write scheme left a window in which a second writer saw an unreadable
  lock, reclaimed it, and appended to the same log - a reproducible duplicate ``response_uid``.
* **Device-second accounting that cannot double-count.** ``meta.json`` keeps two disjoint totals:
  ``device_seconds_attributed``, written *only* by ``append_response`` from the response's own
  measurement, and ``device_seconds_unattributed``, written *only* by
  ``add_unattributed_device_seconds`` for time no single response owns (model load, bulk activation
  capture). Spend is their sum, so a caller that both writes responses and reports a trajectory
  total can no longer bill the same seconds twice (charter §4, D-002).
* **Exactly-once manifest sync.** The delta pushed to ``runs/manifest.json`` carries a per-run
  sequence number that is durable in ``meta.json`` *before* the manifest is touched and is recorded
  in the manifest entry when it lands, so a sync interrupted at any point is replayed on the next
  open and counted exactly once.
* **Mock runs are visibly separate from experimental data** (charter §10): a run id beginning with
  ``mock_`` lives under ``runs/_mock/`` and is flagged ``"is_mock": true`` in the manifest, so no
  fixture can be mistaken for a measured result.

On-disk layout, per run::

    runs/<run_id>/meta.json          run metadata, full ExperimentConfig JSON, config hashes
    runs/<run_id>/problems.jsonl     Problem records (no hidden state)
    runs/<run_id>/truth.jsonl        ProblemTruth records - EVALUATOR ONLY, separate file
    runs/<run_id>/responses.jsonl    append-only AgentResponse records
    runs/<run_id>/trajectories.jsonl append-only completed Trajectory records
    runs/<run_id>/checkpoint.json    resume cursor
    runs/<run_id>/activations/       .npz arrays, git-ignored
    runs/<run_id>/.writer.lock       single-writer lock (pid + hostname + start time)
    runs/_mock/<run_id>/...          the same, for software-test fixtures
"""
from __future__ import annotations

import dataclasses
import json
import os
import socket
import subprocess
import uuid
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Mapping

import numpy as np

from .config import ExperimentConfig, config_hash
from .records import RECORD_SCHEMA_VERSION, AgentResponse, CacheKey, Trajectory
from .task import Problem, ProblemTruth

#: Bump when the on-disk layout changes in a way an older reader would misread. Version 2 split the
#: single ``device_seconds`` total into attributed/unattributed halves and added the manifest sync
#: sequence; ``_migrate_meta`` upgrades a version-1 run in place on open.
STORE_SCHEMA_VERSION = 2

#: Response fields that are *measurement* metadata rather than scientific content. A benign retry
#: after a crash re-runs the same sampling with the same seed and gets the same output, but it is
#: wall-clock-later and takes a slightly different amount of device time; that must not read as a
#: conflicting record. Everything else - prompt, seed, raw output, parse - must match exactly.
VOLATILE_RESPONSE_FIELDS = frozenset({"created_utc", "device_seconds"})
VOLATILE_TRAJECTORY_FIELDS = frozenset({"device_seconds"})

#: Charter §10: mock backends are for software tests only and their fixtures must be visibly
#: separate from experimental data. The separation is by placement here, not by convention.
MOCK_RUN_PREFIX = "mock_"
MOCK_SUBDIR = "_mock"

_MANIFEST_NAME = "manifest.json"
_MANIFEST_LOCK_NAME = ".manifest.lock"
_WRITER_LOCK_NAME = ".writer.lock"

#: The manifest is shared between runs, so a writer waits briefly rather than failing.
_MANIFEST_LOCK_TIMEOUT_S = 10.0

#: Persistent files are readable by the owner's other tools and by a reviewer; an owner-only
#: meta.json or manifest.json is an accident of ``mkstemp``, not a decision.
_ARTIFACT_MODE = 0o644

#: Default budget block used only when creating a manifest from nothing. An existing
#: ``runs/manifest.json`` is authoritative and is never rewritten from these values (charter §4).
_DEFAULT_BUDGET = {
    "ceiling_device_hours": 24.0,
    "pilot_ceiling_device_hours": 1.0,
    "spent_device_hours": 0.0,
    "reserved_for_final_eval_device_hours": 6.0,
    "definition": (
        "accumulated wall-clock seconds during which the frozen model is resident on MPS and "
        "executing forward passes (generation or activation capture); see DECISIONS.md D-002"
    ),
}


# ------------------------------------------------------------------------------------- exceptions
class StoreError(Exception):
    """Base class for run-store failures."""


class StoreLockError(StoreError):
    """Another live writer holds the run log, or the lock could not be taken."""


class ConfigMismatchError(StoreError):
    """The supplied configuration does not hash to the one this run was created with.

    Charter §10: different configurations must never silently reuse each other's results.
    """


class BudgetExceededError(StoreError):
    """The projected spend would cross the device-hour ceiling. The ceiling is never raised."""


class ImmutableRecordError(StoreError):
    """An already-written record would be changed. Raw outputs are immutable (charter §10)."""


# ------------------------------------------------------------------------------ low-level file I/O
def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _write_all(fd: int, data: bytes) -> None:
    """Write every byte. A short write is legal for ``os.write`` and must not silently truncate."""
    view = memoryview(data)
    while view:
        view = view[os.write(fd, view) :]


def _fsync_dir(path: Path) -> None:
    """Persist a directory entry, so an ``os.replace`` survives a power loss, not just a crash."""
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        try:
            _write_all(fd, data)
            os.fsync(fd)
        finally:
            os.close(fd)
        os.chmod(tmp, _ARTIFACT_MODE)  # mkstemp creates 0600; these files are meant to be read
        os.replace(tmp, path)
    except BaseException:
        # Leaving a stray ".tmp" behind would be mistaken for a real artifact later.
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    _fsync_dir(path.parent)


def _atomic_write_json(path: Path, obj: Any) -> None:
    _atomic_write_bytes(path, (json.dumps(obj, indent=2, sort_keys=False) + "\n").encode("utf-8"))


def _atomic_write_jsonl(path: Path, rows: list[Mapping[str, Any]]) -> None:
    body = "".join(json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n" for r in rows)
    _atomic_write_bytes(path, body.encode("utf-8"))


def _append_jsonl(path: Path, obj: Mapping[str, Any]) -> int:
    """Append one record durably and return the byte offset it was written at.

    The record is serialized in full before the descriptor is opened, so the single ``write`` into
    an ``O_APPEND`` descriptor is line-atomic against any other appender, and the ``fsync`` before
    return is what makes the charter's "saved immediately" literally true.
    """
    data = (json.dumps(obj, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, _ARTIFACT_MODE)
    try:
        offset = os.lseek(fd, 0, os.SEEK_END)
        _write_all(fd, data)
        os.fsync(fd)
    finally:
        os.close(fd)
    return offset


def _decode_record(raw: bytes) -> dict | None:
    """One log line as a record, or None if it is not a complete one.

    The file has a single appender, so damage can only ever be at the tail: either a line with no
    terminating newline (killed mid-write) or a line that does not parse (a partial record that
    happened to contain a newline).
    """
    if not raw.endswith(b"\n"):
        return None
    try:
        obj = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    return obj if isinstance(obj, dict) else None


def _iter_jsonl(path: Path) -> Iterator[tuple[int, dict]]:
    """Stream ``(byte offset, record)`` for every complete record, stopping at the first bad byte.

    A generator rather than a list: a finished run's ``responses.jsonl`` is the largest file in the
    project, and neither ``open`` nor ``iter_responses`` has any reason to hold all of it in memory.
    """
    if not path.exists():
        return
    offset = 0
    with open(path, "rb") as fh:
        for raw in fh:
            obj = _decode_record(raw)
            if obj is None:
                return
            yield offset, obj
            offset += len(raw)


def _good_prefix(path: Path) -> tuple[int, int]:
    """Return (number of complete records, byte length of the intact prefix).

    Everything before the first damaged byte is intact and everything from there on is
    unrecoverable, so this is what a torn-tail repair keeps.
    """
    if not path.exists():
        return 0, 0
    n = 0
    end = 0
    with open(path, "rb") as fh:
        for raw in fh:
            if _decode_record(raw) is None:
                break
            n += 1
            end += len(raw)
    return n, end


def _truncate_to(path: Path, size: int) -> None:
    fd = os.open(path, os.O_WRONLY)
    try:
        os.ftruncate(fd, size)
        os.fsync(fd)
    finally:
        os.close(fd)


def _read_line_at(path: Path, offset: int) -> dict:
    with open(path, "rb") as fh:
        fh.seek(offset)
        raw = fh.readline()
    return json.loads(raw.decode("utf-8"))


# -------------------------------------------------------------------------------------- locking
def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # exists, owned by another user
    return True


def _machine_id() -> str:
    """A STABLE identifier for this machine.

    A lock is only reclaimable when its holder's process is dead *on this machine*, so the identity
    check has to survive things that are not machine changes. ``socket.gethostname()` does not: this
    laptop's DHCP hostname changed from ``Mahers-MBP.hbs.edu`` to
    ``dhcp-10-250-189-133.harvard.edu`` between two runs, which made a lock left by a dead local
    process permanently unreclaimable and blocked read access to a completed run. The hardware UUID
    (macOS) or machine-id (Linux) does not move with the network; ``uuid.getnode()`` is the fallback.
    The human-readable hostname is still recorded, for the error message only.
    """
    for path in ("/etc/machine-id", "/var/lib/dbus/machine-id"):
        try:
            with open(path, encoding="utf-8") as fh:
                v = fh.read().strip()
            if v:
                return f"machine-id:{v}"
        except OSError:
            pass
    if sys.platform == "darwin":
        try:
            out = subprocess.run(
                ["/usr/sbin/ioreg", "-rd1", "-c", "IOPlatformExpertDevice"],
                capture_output=True, text=True, timeout=10,
            ).stdout
            for line in out.splitlines():
                if "IOPlatformUUID" in line:
                    return "ioplatform:" + line.split('"')[-2]
        except Exception:
            pass
    return f"node:{uuid.getnode():012x}"


def _lock_payload() -> dict:
    return {
        "pid": os.getpid(),
        "hostname": socket.gethostname(),
        "machine_id": _machine_id(),
        "started_utc": _utc_now(),
        "argv": " ".join(sys.argv[:3]),
    }


#: How many times a lock may be reclaimed within one acquisition before we conclude that something
#: other than a dead writer is deleting lock files.
_MAX_RECLAIMS = 3


def _create_lock_file(path: Path) -> None:
    """Publish a complete lock payload at ``path``, or raise ``FileExistsError``.

    The payload is written to a temporary file, fsync'd, and hard-linked into place. ``os.link``
    fails if the name already exists, so it is as exclusive as ``O_CREAT|O_EXCL`` *and* the lock is
    never observable while empty. That window mattered: an empty lock was indistinguishable from a
    corrupt one, so a second writer reclaimed it and appended to a log that already had a writer.
    """
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        try:
            _write_all(fd, (json.dumps(_lock_payload()) + "\n").encode("utf-8"))
            os.fsync(fd)
        finally:
            os.close(fd)
        os.link(tmp, path)
    finally:
        os.unlink(tmp)


def _acquire_lock(
    path: Path, *, kind: str, timeout: float = 0.0, poll: float = 0.02
) -> tuple[int, dict | None]:
    """Take an exclusive lock file. Returns (fd, info about a reclaimed stale holder or None).

    A *readable* lock whose recorded pid is no longer alive on this host is stale - the writer died
    - and is the only case that may be reclaimed. A lock held by a live pid, written on a different
    host where liveness cannot be checked, or not readable as a payload at all is respected: two
    writers on one run log would interleave appends and silently corrupt the record. ``timeout`` is
    0 for the per-run writer lock (a second writer is a bug, so fail loudly and at once) and small
    but positive for the manifest lock, whose critical sections are a few milliseconds long and
    where waiting is the correct behaviour.
    """
    deadline = time.monotonic() + timeout
    reclaimed: dict | None = None
    reclaims = 0
    while True:
        try:
            _create_lock_file(path)
        except FileExistsError:
            holder = _read_lock(path)
            if holder is None:
                raise StoreLockError(
                    f"{kind} lock at {path} exists but does not contain a lock payload. Locks are "
                    "linked into place fully written, so this file was not produced by a healthy "
                    "writer and is never reclaimed automatically; check that no writer is running "
                    "and remove it by hand."
                ) from None
            # Compare stable machine identity, falling back to the hostname only for locks written
            # before machine_id was recorded.
            holder_machine = holder.get("machine_id")
            same_machine = (
                holder_machine == _machine_id() if holder_machine
                else holder["hostname"] == socket.gethostname()
            )
            if not same_machine:
                # Liveness is not checkable from here, so a foreign lock is respected.
                stale_reason: str | None = None
            elif _pid_alive(int(holder["pid"])):
                stale_reason = None
            else:
                stale_reason = "pid no longer alive"

            if stale_reason is not None and reclaims < _MAX_RECLAIMS:
                reclaimed = {**holder, "reason": stale_reason}
                reclaims += 1
                try:
                    os.unlink(path)
                except FileNotFoundError:
                    pass
                continue
            if time.monotonic() >= deadline:
                raise StoreLockError(
                    f"{kind} lock at {path} is held by pid {holder['pid']} on host "
                    f"{holder['hostname']!r} since {holder['started_utc']}; "
                    "a run log has exactly one writer"
                ) from None
            time.sleep(poll)
            continue
        fd = os.open(path, os.O_RDONLY)
        if reclaimed is not None:
            reclaimed = {**reclaimed, "reclaimed_utc": _utc_now()}
        return fd, reclaimed


def _read_lock(path: Path) -> dict | None:
    """The lock payload, or None if this file is not one written by ``_create_lock_file``."""
    try:
        text = path.read_text(encoding="utf-8")
    except (FileNotFoundError, UnicodeDecodeError):
        return None
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict):
        return None
    return obj if {"pid", "hostname", "started_utc"} <= set(obj) else None


def _release_lock(fd: int, path: Path) -> None:
    holder = _read_lock(path)
    os.close(fd)
    if holder is not None and holder["pid"] == os.getpid():
        path.unlink(missing_ok=True)


# ------------------------------------------------------------------------------- run placement
def is_mock_run(run_id: str) -> bool:
    """Charter §10: a ``mock_`` run is a software-test fixture, never an experimental result."""
    return run_id.startswith(MOCK_RUN_PREFIX)


def run_directory(root: str | os.PathLike[str], run_id: str) -> Path:
    """Where a run's files live under ``runs/``. Mock runs are quarantined in ``_mock/``."""
    root = Path(root)
    return root / MOCK_SUBDIR / run_id if is_mock_run(run_id) else root / run_id


# ------------------------------------------------------------------------------- manifest writer
class ManifestWriter:
    """The only writer of ``runs/manifest.json``.

    The manifest is shared project state (AC-01) that already exists with a fixed set of top-level
    keys. Every method here is a locked read-modify-write of the *whole* document: unknown keys are
    read back and written out untouched, so a later schema addition made by hand is never dropped.
    """

    def __init__(self, root: str | os.PathLike[str], *, create: bool = True) -> None:
        root = Path(root)
        self.root = root
        self.path = root / _MANIFEST_NAME
        self.lock_path = root / _MANIFEST_LOCK_NAME
        if not self.path.exists():
            if not create:
                raise FileNotFoundError(self.path)
            root.mkdir(parents=True, exist_ok=True)
            with self._locked() as doc:
                # Re-checked *inside* the lock. The existence test above is only a fast path; a
                # manifest that appeared since then is hand-authored project state (budget, frozen
                # hashes, notes) and seeding the skeleton over it would destroy all of it.
                if not doc:
                    doc.update(self._skeleton())

    # -- internals
    def _skeleton(self) -> dict:
        now = _utc_now()
        return {
            "schema_version": 1,
            "project": "recovering-from-false-consensus",
            "created_utc": now,
            "updated_utc": now,
            "notes": (
                "Single writer: fcons.store. Stable run ids; config hashes; status; output "
                "locations. Never edit by hand while a run is active."
            ),
            "budget": dict(_DEFAULT_BUDGET),
            "frozen": {
                "protocol_hash": None,
                "model_revision": None,
                "config_hashes": {},
                "frozen_at_utc": None,
            },
            "runs": [],
        }

    class _Txn:
        """Context manager yielding the manifest document; writes it back atomically on exit."""

        def __init__(self, owner: "ManifestWriter") -> None:
            self._owner = owner
            self._fd: int | None = None
            self.doc: dict = {}

        def __enter__(self) -> dict:
            self._fd, _ = _acquire_lock(
                self._owner.lock_path, kind="manifest", timeout=_MANIFEST_LOCK_TIMEOUT_S
            )
            if self._owner.path.exists():
                self.doc = json.loads(self._owner.path.read_text(encoding="utf-8"))
            else:
                self.doc = {}
            return self.doc

        def __exit__(self, exc_type, exc, tb) -> None:
            try:
                if exc_type is None and self.doc:
                    self.doc["updated_utc"] = _utc_now()
                    _atomic_write_json(self._owner.path, self.doc)
            finally:
                if self._fd is not None:
                    _release_lock(self._fd, self._owner.lock_path)

    def _locked(self) -> "ManifestWriter._Txn":
        return ManifestWriter._Txn(self)

    @staticmethod
    def _find(doc: dict, run_id: str) -> dict | None:
        for entry in doc.get("runs", []):
            if entry.get("run_id") == run_id:
                return entry
        return None

    # -- public API
    def read(self) -> dict:
        """The manifest as written on disk (no lock needed: whole-file atomic replacement)."""
        return json.loads(self.path.read_text(encoding="utf-8"))

    def budget(self) -> dict:
        """The budget block, or ``StoreError`` if it is absent or incomplete.

        Defaulting a missing ceiling would silently raise it, which charter §4 forbids outright.
        """
        doc = self.read()
        if "budget" not in doc:
            raise StoreError(f"{self.path} has no budget block; charter §4 requires a ceiling")
        block = doc["budget"]
        missing = {"ceiling_device_hours", "spent_device_hours"} - set(block)
        if missing:
            raise StoreError(f"{self.path} budget block is missing {sorted(missing)}")
        return block

    def register_run(
        self,
        run_id: str,
        config_hash_: str,
        output_dir: str,
        status: str = "running",
        total_cells: int = 0,
    ) -> None:
        """Idempotently record a run. Re-registering under a different config hash is an error.

        ``is_mock`` is derived from the run id rather than passed in, so a fixture cannot be
        registered as experimental data by forgetting an argument (charter §10).
        """
        with self._locked() as doc:
            doc.setdefault("runs", [])
            entry = self._find(doc, run_id)
            if entry is None:
                doc["runs"].append(
                    {
                        "run_id": run_id,
                        "config_hash": config_hash_,
                        "output_dir": output_dir,
                        "status": status,
                        "is_mock": is_mock_run(run_id),
                        "total_cells": int(total_cells),
                        "completed_cells": 0,
                        "device_hours": 0.0,
                        "manifest_sync_seq": 0,
                        "created_utc": _utc_now(),
                        "updated_utc": _utc_now(),
                    }
                )
                return
            if entry.get("config_hash") != config_hash_:
                raise ConfigMismatchError(
                    f"run {run_id!r} is registered with config hash {entry.get('config_hash')!r}, "
                    f"not {config_hash_!r}"
                )
            entry["output_dir"] = output_dir
            entry["status"] = status
            entry["is_mock"] = is_mock_run(run_id)
            if total_cells:
                entry["total_cells"] = int(total_cells)
            entry["updated_utc"] = _utc_now()

    def update_run(self, run_id: str, **fields: Any) -> None:
        with self._locked() as doc:
            entry = self._find(doc, run_id)
            if entry is None:
                raise KeyError(f"run {run_id!r} is not registered in {self.path}")
            if "config_hash" in fields and fields["config_hash"] != entry.get("config_hash"):
                raise ConfigMismatchError(
                    f"refusing to rewrite the config hash of run {run_id!r}"
                )
            entry.update(fields)
            entry["updated_utc"] = _utc_now()

    def add_device_hours(self, hours: float) -> float:
        """Accumulate *measured* spend not tied to a run's sync sequence. Returns the new total.

        Real spend is recorded even if it crosses the ceiling: hiding an overrun would make the
        budget report wrong. ``assert_within_budget`` is the gate that stops work *before* it runs.
        """
        if hours < 0:
            raise ValueError("device hours must be non-negative")
        with self._locked() as doc:
            budget = doc.setdefault("budget", dict(_DEFAULT_BUDGET))
            total = self._spent_hours(budget) + float(hours)
            budget["spent_device_hours"] = total
        return total

    def _spent_hours(self, budget: Mapping[str, Any]) -> float:
        """Spend so far. A budget block that does not record it is corrupt, not empty: defaulting
        to zero here would erase every hour already charged against the charter §4 ceiling."""
        if "spent_device_hours" not in budget:
            raise StoreError(f"{self.path} budget block has no spent_device_hours")
        return float(budget["spent_device_hours"])

    def apply_run_device_seconds(self, run_id: str, *, seq: int, seconds: float) -> float:
        """Add one run's measured seconds to the budget **exactly once**. Returns hours applied.

        ``seq`` is that run's monotonically increasing sync sequence number, made durable in its
        ``meta.json`` *before* this call. The number that landed is recorded on the run's manifest
        entry, so a sync interrupted between the two writes is replayed on the next open and
        recognised here as already applied - which is what makes the accounting exactly-once rather
        than at-least-once (charter §4).
        """
        if seconds < 0:
            raise ValueError("device seconds must be non-negative")
        hours = float(seconds) / 3600.0
        with self._locked() as doc:
            entry = self._find(doc, run_id)
            if entry is None:
                raise KeyError(f"run {run_id!r} is not registered in {self.path}")
            # A run registered before sequence numbers existed has applied nothing under one.
            if int(entry.get("manifest_sync_seq", 0)) >= int(seq):
                return 0.0
            budget = doc.setdefault("budget", dict(_DEFAULT_BUDGET))
            budget["spent_device_hours"] = self._spent_hours(budget) + hours
            entry["manifest_sync_seq"] = int(seq)
            entry["updated_utc"] = _utc_now()
        return hours

    def budget_remaining(self) -> float:
        budget = self.budget()
        return float(budget["ceiling_device_hours"]) - float(budget["spent_device_hours"])

    def assert_within_budget(self, projected_hours: float) -> None:
        """Refuse to start work that would cross the ceiling (charter §4: reduce scope instead)."""
        if projected_hours < 0:
            raise ValueError("projected hours must be non-negative")
        remaining = self.budget_remaining()
        if projected_hours > remaining:
            budget = self.budget()
            raise BudgetExceededError(
                f"projected {projected_hours:.3f} device-hours exceeds the remaining "
                f"{remaining:.3f} (ceiling {budget['ceiling_device_hours']}, spent "
                f"{budget['spent_device_hours']}). Charter §4: reduce conditions or cases; "
                "never raise the ceiling."
            )


# ------------------------------------------------------------------------------------- run store
class RunStore:
    """One run directory, opened by exactly one writer.

    Use as a context manager; ``close`` releases the lock and flushes device-second accounting to
    the manifest.
    """

    def __init__(
        self,
        run_dir: Path,
        run_id: str,
        root: Path,
        lock_fd: int,
        meta: dict,
    ) -> None:
        # Not part of the public API: construct through ``RunStore.open``.
        self.run_dir = run_dir
        self.run_id = run_id
        self.root = root
        self._lock_fd: int | None = lock_fd
        self._meta = meta
        self._resp_index: dict[str, tuple[int, str]] = {}
        self._traj_index: dict[tuple[str, str, int, str], str] = {}

    # ---------------------------------------------------------------- paths
    @property
    def meta_path(self) -> Path:
        return self.run_dir / "meta.json"

    @property
    def problems_path(self) -> Path:
        return self.run_dir / "problems.jsonl"

    @property
    def truth_path(self) -> Path:
        return self.run_dir / "truth.jsonl"

    @property
    def responses_path(self) -> Path:
        return self.run_dir / "responses.jsonl"

    @property
    def trajectories_path(self) -> Path:
        return self.run_dir / "trajectories.jsonl"

    @property
    def checkpoint_path(self) -> Path:
        return self.run_dir / "checkpoint.json"

    @property
    def activations_dir(self) -> Path:
        return self.run_dir / "activations"

    @property
    def lock_path(self) -> Path:
        return self.run_dir / _WRITER_LOCK_NAME

    @property
    def config_hash(self) -> str:
        return str(self._meta["config_hash"])

    @property
    def is_mock(self) -> bool:
        return is_mock_run(self.run_id)

    # ---------------------------------------------------------------- open / close
    @classmethod
    def open(
        cls,
        root: str | os.PathLike[str],
        run_id: str,
        *,
        config: ExperimentConfig | None = None,
        create: bool = False,
    ) -> "RunStore":
        """Open (or create) a run for writing.

        ``root`` is the ``runs/`` directory; a ``mock_`` run is placed under ``runs/_mock/``. If the
        run already exists and ``config`` is given, its hash must match the stored one or
        ``ConfigMismatchError`` is raised - a changed configuration must never inherit another run's
        cached results (charter §10).
        """
        root = Path(root)
        run_dir = run_directory(root, run_id)
        if not run_dir.exists():
            if not create:
                raise FileNotFoundError(
                    f"run {run_id!r} does not exist at {run_dir}; pass create=True to start it"
                )
            if config is None:
                raise ValueError("creating a run requires its ExperimentConfig")
            run_dir.mkdir(parents=True)
        (run_dir / "activations").mkdir(exist_ok=True)

        lock_fd, reclaimed = _acquire_lock(run_dir / _WRITER_LOCK_NAME, kind="writer")
        try:
            meta_path = run_dir / "meta.json"
            if meta_path.exists():
                meta = _migrate_meta(json.loads(meta_path.read_text(encoding="utf-8")))
                if config is not None and config.hash != meta["config_hash"]:
                    raise ConfigMismatchError(
                        f"run {run_id!r} was created with config hash {meta['config_hash']!r} "
                        f"but was opened with {config.hash!r}; start a new run id instead of "
                        "reusing these results"
                    )
            else:
                if not create:
                    raise FileNotFoundError(f"{meta_path} is missing; the run is not initialized")
                if config is None:
                    raise ValueError("creating a run requires its ExperimentConfig")
                meta = cls._new_meta(run_id, config)
            store = cls(run_dir, run_id, root, lock_fd, meta)
            store._repair_logs()
            store._rebuild_indexes()
            if reclaimed is not None:
                # Visible later: a run whose lock was reclaimed had a writer die mid-flight.
                meta["lock_reclamations"].append(reclaimed)
            meta["opened_utc"] = _utc_now()
            meta["record_schema_version"] = RECORD_SCHEMA_VERSION
            store._save_meta()
            store.sync_manifest()  # registers the run, then replays any interrupted sync
            return store
        except BaseException:
            _release_lock(lock_fd, run_dir / _WRITER_LOCK_NAME)
            raise

    @classmethod
    def open_read_only(cls, root: str | os.PathLike[str], run_id: str) -> "RunStore":
        """Open a completed run for READING, without taking the writer lock.

        Analysis never writes, so making it contend for the single-writer lock is both unnecessary
        and actively harmful: a lock left behind by a dead process blocks reading a finished run's
        results. A store built this way has ``_lock_fd is None``, so every write method already
        refuses through ``_require_open`` — the read-only guarantee is structural, not a flag that
        could be forgotten. Log repair is skipped for the same reason (it truncates), so a torn tail
        is simply not indexed here.
        """
        root = Path(root)
        run_dir = run_directory(root, run_id)
        meta_path = run_dir / "meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(
                f"run {run_id!r} has no meta.json under {run_dir}; it was never initialized"
            )
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        store = cls(run_dir, run_id, root, None, meta)  # type: ignore[arg-type]
        store._rebuild_indexes()
        return store

    @staticmethod
    def _new_meta(run_id: str, config: ExperimentConfig) -> dict:
        now = _utc_now()
        return {
            "store_schema_version": STORE_SCHEMA_VERSION,
            "record_schema_version": RECORD_SCHEMA_VERSION,
            "run_id": run_id,
            "is_mock": is_mock_run(run_id),
            "created_utc": now,
            "updated_utc": now,
            "opened_utc": now,
            "status": "running",
            "config_hash": config.hash,
            "config_hashes": {
                "experiment": config.hash,
                "task": config.task.hash,
                "protocol": config.protocol.hash,
                "model": config.model.hash,
            },
            "config": json.loads(config.to_json()),
            # Two disjoint halves so the same second cannot be billed twice; see the module
            # docstring. Only append_response writes the first, only
            # add_unattributed_device_seconds writes the second.
            "device_seconds_attributed": 0.0,
            "device_seconds_unattributed": 0.0,
            "device_seconds_synced_to_manifest": 0.0,
            "manifest_sync_seq": 0,
            "manifest_sync_pending": None,
            "n_problems": 0,
            "problems_hash": None,
            "truth_hash": None,
            "lock_reclamations": [],
            "log_repairs": [],
        }

    def close(self) -> None:
        """Release the writer lock. Idempotent, so it is safe in a ``finally``."""
        if self._lock_fd is None:
            return
        try:
            self.sync_manifest()
            self._save_meta()
        finally:
            _release_lock(self._lock_fd, self.lock_path)
            self._lock_fd = None

    def __enter__(self) -> "RunStore":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _require_open(self) -> None:
        if self._lock_fd is None:
            raise StoreLockError(f"run {self.run_id!r} is closed; reopen it before writing")

    # ---------------------------------------------------------------- recovery and indexes
    def _repair_logs(self) -> None:
        """Truncate a torn tail off each append-only log and record what was discarded."""
        for path in (self.responses_path, self.trajectories_path):
            if not path.exists():
                continue
            kept, end = _good_prefix(path)
            total = path.stat().st_size
            if end == total:
                continue
            _truncate_to(path, end)
            self._meta["log_repairs"].append(
                {
                    "file": path.name,
                    "repaired_utc": _utc_now(),
                    "kept_records": kept,
                    "discarded_bytes": total - end,
                    "truncated_to": end,
                }
            )

    def _rebuild_indexes(self) -> None:
        """Rebuild the response and trajectory indexes from the logs themselves.

        The logs are the only source of truth about what is finished; an index file could disagree
        with them after a crash, so there is no index file (charter §10: idempotent execution).
        """
        self._resp_index.clear()
        for offset, obj in _iter_jsonl(self.responses_path):
            self._resp_index[str(obj["response_uid"])] = (offset, _response_content_hash(obj))
        self._traj_index.clear()
        for _, obj in _iter_jsonl(self.trajectories_path):
            self._traj_index[_trajectory_key_of(obj)] = _trajectory_content_hash(obj)

    # ---------------------------------------------------------------- metadata
    def _save_meta(self) -> None:
        self._meta["updated_utc"] = _utc_now()
        _atomic_write_json(self.meta_path, self._meta)

    def meta(self) -> dict:
        return json.loads(json.dumps(self._meta))

    def set_status(self, status: str) -> None:
        self._require_open()
        self._meta["status"] = status
        self._save_meta()
        ManifestWriter(self.root).update_run(self.run_id, status=status)

    # ---------------------------------------------------------------- problems and truth
    def write_problems(
        self, problems: list[Problem], truths: Mapping[str, ProblemTruth]
    ) -> None:
        """Write the problem set once. Re-writing the identical set is a no-op; changing it is not.

        ``truth.jsonl`` is a separate file so that nothing on the runner's path ever opens it
        (charter §5: the hidden state reaches only the evaluator). A recorded hash that matches is
        a no-op only if both files still hash to what was recorded; if one of them was damaged or
        truncated, they are rewritten rather than trusted.
        """
        self._require_open()
        prob_rows = [p.as_dict() for p in problems]
        truth_rows = [truths[p.problem_uid].as_dict() for p in problems]
        p_hash = config_hash(prob_rows, length=32)
        t_hash = config_hash(truth_rows, length=32)
        stored_p = self._meta["problems_hash"]
        if stored_p is not None:
            if stored_p != p_hash or self._meta["truth_hash"] != t_hash:
                raise ImmutableRecordError(
                    f"run {self.run_id!r} already has a problem set (hash {stored_p}); a different "
                    f"set (hash {p_hash}) would invalidate every response already recorded"
                )
            if self._on_disk_hash(self.problems_path) == p_hash and (
                self._on_disk_hash(self.truth_path) == t_hash
            ):
                return
        _atomic_write_jsonl(self.problems_path, prob_rows)
        _atomic_write_jsonl(self.truth_path, truth_rows)
        self._meta["problems_hash"] = p_hash
        self._meta["truth_hash"] = t_hash
        self._meta["n_problems"] = len(prob_rows)
        self._save_meta()

    @staticmethod
    def _on_disk_hash(path: Path) -> str:
        return config_hash([obj for _, obj in _iter_jsonl(path)], length=32)

    def load_problems(self) -> list[Problem]:
        """The problem set, verified against the hash recorded when it was written.

        Charter §5: this is the only way to get the problems and it must not hand back the hidden
        state, so it does not open ``truth.jsonl`` at all. The evaluator calls ``load_truth``.
        """
        stored = self._meta["problems_hash"]
        if stored is None:
            raise StoreError(f"run {self.run_id!r} has no problem set; call write_problems first")
        rows = [obj for _, obj in _iter_jsonl(self.problems_path)]
        actual = config_hash(rows, length=32)
        if actual != stored:
            raise StoreError(
                f"{self.problems_path} hashes to {actual} but meta.json recorded {stored}; the "
                "problem set changed or was truncated, so every response recorded against it is "
                "no longer interpretable"
            )
        return [Problem.from_dict(obj) for obj in rows]

    def load_truth(self) -> dict[str, ProblemTruth]:
        """Evaluator-only: the hidden states, verified against their recorded hash (charter §5).

        Nothing on the runner's path may call this. It is deliberately a separate method reading a
        separate file, so "I loaded the problems" can never mean "I am holding the answers".
        """
        stored = self._meta["truth_hash"]
        if stored is None:
            raise StoreError(f"run {self.run_id!r} has no truth file; call write_problems first")
        rows = [obj for _, obj in _iter_jsonl(self.truth_path)]
        actual = config_hash(rows, length=32)
        if actual != stored:
            raise StoreError(
                f"{self.truth_path} hashes to {actual} but meta.json recorded {stored}; the "
                "evaluator's ground truth no longer matches the set the run was scored against"
            )
        return {obj["problem_uid"]: ProblemTruth.from_dict(obj) for obj in rows}

    # ---------------------------------------------------------------- responses
    def has_response(self, cache_key: CacheKey | str) -> bool:
        return _uid_of(cache_key) in self._resp_index

    def get_response(self, cache_key: CacheKey | str) -> AgentResponse | None:
        entry = self._resp_index.get(_uid_of(cache_key))
        if entry is None:
            return None
        return AgentResponse.from_dict(_read_line_at(self.responses_path, entry[0]))

    def append_response(self, response: AgentResponse) -> bool:
        """Save one completed response durably. Returns True if it was newly written.

        A benign retry (same uid, identical content) returns False and changes nothing, including
        the device-second total - that is what keeps accounting correct across an interruption. A
        retry with *different* content under the same uid raises ``ImmutableRecordError``.

        The uid is checked against the cache key it claims to come from. Everything in this module
        - the duplicate check, the resume decision, "has this work already been done" - rests on
        that derivation, and until now nothing verified it (charter §10).
        """
        self._require_open()
        if response.run_id != self.run_id:
            raise StoreError(
                f"response {response.response_uid!r} belongs to run {response.run_id!r}, not "
                f"{self.run_id!r}; a record written into the wrong log is lost work"
            )
        derived = CacheKey(**response.cache_key).uid
        if derived != response.response_uid:
            raise StoreError(
                f"response_uid {response.response_uid!r} is not the uid of its own cache key "
                f"({derived!r}); the idempotence check would then compare unrelated work"
            )
        row = response.as_dict()
        uid = response.response_uid
        content = _response_content_hash(row)
        existing = self._resp_index.get(uid)
        if existing is not None:
            if existing[1] == content:
                return False
            raise ImmutableRecordError(
                f"response_uid {uid!r} is already recorded with different content; raw outputs are "
                "immutable (charter §10). A changed prompt, seed or output means a changed cache "
                "key, so it belongs under a new uid."
            )
        offset = _append_jsonl(self.responses_path, row)
        self._resp_index[uid] = (offset, content)
        if response.device_seconds:
            self._meta["device_seconds_attributed"] = (
                float(self._meta["device_seconds_attributed"]) + float(response.device_seconds)
            )
            self._save_meta()
        return True

    def iter_responses(self) -> Iterator[AgentResponse]:
        for _, obj in _iter_jsonl(self.responses_path):
            yield AgentResponse.from_dict(obj)

    # ---------------------------------------------------------------- trajectories
    def has_trajectory(
        self, problem_uid: str, condition: str, sampling_seed: int, branch_id: str = ""
    ) -> bool:
        return (problem_uid, condition, int(sampling_seed), branch_id) in self._traj_index

    def append_trajectory(self, trajectory: Trajectory) -> bool:
        """Save one completed trajectory. Same idempotence contract as ``append_response``."""
        self._require_open()
        row = trajectory.as_dict()
        key = _trajectory_key_of(row)
        content = _trajectory_content_hash(row)
        existing = self._traj_index.get(key)
        if existing is not None:
            if existing == content:
                return False
            raise ImmutableRecordError(
                f"trajectory {key} is already recorded with different content; completed "
                "trajectories are immutable (charter §10)"
            )
        _append_jsonl(self.trajectories_path, row)
        self._traj_index[key] = content
        return True

    def iter_trajectories(self) -> Iterator[Trajectory]:
        known = {f.name for f in dataclasses.fields(Trajectory)}
        for _, obj in _iter_jsonl(self.trajectories_path):
            yield Trajectory(**{k: v for k, v in obj.items() if k in known})

    # ---------------------------------------------------------------- checkpoint
    def set_checkpoint(self, **fields: Any) -> dict:
        """Merge ``fields`` into the resume cursor and persist it atomically."""
        self._require_open()
        cur = self.get_checkpoint()
        cur.update(fields)
        cur["updated_utc"] = _utc_now()
        _atomic_write_json(self.checkpoint_path, cur)
        return cur

    def get_checkpoint(self) -> dict:
        if not self.checkpoint_path.exists():
            return {}
        return json.loads(self.checkpoint_path.read_text(encoding="utf-8"))

    # ---------------------------------------------------------------- budget
    def device_seconds(self) -> float:
        """Total measured device time for this run: attributed + unattributed."""
        return float(self._meta["device_seconds_attributed"]) + float(
            self._meta["device_seconds_unattributed"]
        )

    def add_unattributed_device_seconds(self, seconds: float) -> float:
        """Record device time **no single response owns** (model load, bulk activation capture).

        Per-response time is accumulated by ``append_response`` from the response's own measurement
        and is kept in a different field. The name is long on purpose: passing a trajectory's total
        here after its responses were appended is exactly the double-count this split exists to
        make impossible (charter §4).
        """
        self._require_open()
        if seconds < 0:
            raise ValueError("device seconds must be non-negative")
        self._meta["device_seconds_unattributed"] = float(
            self._meta["device_seconds_unattributed"]
        ) + float(seconds)
        self._save_meta()
        self.sync_manifest()
        return self.device_seconds()

    def sync_manifest(self) -> float:
        """Push the unsynced device-second delta to the manifest. Returns the hours it applied.

        The guarantee is exactly-once, not best-effort. A delta is first recorded in ``meta.json``
        as a *pending* sync carrying a fresh sequence number, then applied to the manifest, then
        cleared. A crash before the manifest write leaves the pending record, which the next open
        replays; a crash after it leaves the same pending record, which the manifest recognises by
        sequence number and ignores. Either way every measured second reaches the budget once.
        """
        manifest = ManifestWriter(self.root)
        pending = self._meta["manifest_sync_pending"]
        if pending is None:
            total = self.device_seconds()
            delta = total - float(self._meta["device_seconds_synced_to_manifest"])
            if delta > 0:
                seq = int(self._meta["manifest_sync_seq"]) + 1
                pending = {"seq": seq, "device_seconds": delta}
                self._meta["manifest_sync_seq"] = seq
                self._meta["manifest_sync_pending"] = pending
                self._meta["device_seconds_synced_to_manifest"] = total
                self._save_meta()
        self._register_in_manifest()
        applied = 0.0
        if pending is not None:
            applied = manifest.apply_run_device_seconds(
                self.run_id,
                seq=int(pending["seq"]),
                seconds=float(pending["device_seconds"]),
            )
            self._meta["manifest_sync_pending"] = None
            self._save_meta()
        manifest.update_run(
            self.run_id,
            completed_cells=len(self._traj_index),
            device_hours=self.device_seconds() / 3600.0,
            status=self._meta["status"],
        )
        return applied

    def _register_in_manifest(self) -> None:
        ManifestWriter(self.root).register_run(
            self.run_id,
            self.config_hash,
            os.path.relpath(self.run_dir, self.root.parent),
            status=self._meta["status"],
            total_cells=int(self.get_checkpoint().get("total_cells", 0) or 0),
        )

    # ---------------------------------------------------------------- activations
    def _activation_path(self, key: str) -> Path:
        safe = all(c.isalnum() or c in "._-" for c in key) and key not in ("", ".", "..")
        name = key if safe else "k" + config_hash(key, length=32)
        return self.activations_dir / f"{name}.npz"

    def save_activation(self, key: str, arrays: dict[str, np.ndarray]) -> str:
        """Store one activation bundle atomically and return its absolute path.

        Records should persist the *key*, not this path, so nothing durable depends on where the
        run directory happens to live (charter §10: activations outside git, located by manifest).
        """
        self._require_open()
        path = self._activation_path(key)
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as fh:
                np.savez(fh, **arrays)
                fh.flush()
                os.fsync(fh.fileno())
            os.chmod(tmp, _ARTIFACT_MODE)
            os.replace(tmp, path)
        except BaseException:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise
        _fsync_dir(path.parent)
        return str(path)

    def has_activation(self, key: str) -> bool:
        return self._activation_path(key).exists()

    def load_activation(self, key: str) -> dict[str, np.ndarray]:
        path = self._activation_path(key)
        with np.load(path) as z:
            return {name: z[name] for name in z.files}

    # ---------------------------------------------------------------- reporting
    def stats(self) -> dict:
        total_cells = int(self.get_checkpoint().get("total_cells", 0) or 0)
        completed = len(self._traj_index)
        device_seconds = self.device_seconds()
        return {
            "run_id": self.run_id,
            "is_mock": self.is_mock,
            "config_hash": self.config_hash,
            "status": self._meta["status"],
            "n_problems": int(self._meta["n_problems"]),
            "n_responses": len(self._resp_index),
            "n_trajectories": completed,
            "total_cells": total_cells,
            "completed_cells": completed,
            "fraction_complete": (completed / total_cells) if total_cells else None,
            "device_seconds": device_seconds,
            "device_seconds_attributed": float(self._meta["device_seconds_attributed"]),
            "device_seconds_unattributed": float(self._meta["device_seconds_unattributed"]),
            "device_hours": device_seconds / 3600.0,
            "device_seconds_synced_to_manifest": float(
                self._meta["device_seconds_synced_to_manifest"]
            ),
            "n_lock_reclamations": len(self._meta["lock_reclamations"]),
            "n_log_repairs": len(self._meta["log_repairs"]),
        }


# --------------------------------------------------------------------------------------- helpers
def _migrate_meta(meta: dict) -> dict:
    """Bring an on-disk ``meta.json`` up to ``STORE_SCHEMA_VERSION`` or refuse to read it.

    Version 1 kept one ``device_seconds`` total that mixed per-response measurements with time
    added explicitly by the caller. Nothing on disk records how it was split, so the whole of it is
    carried forward as unattributed: the *sum* - which is what the budget spends - is preserved
    exactly, and no second is invented or dropped.
    """
    version = int(meta["store_schema_version"])
    if version > STORE_SCHEMA_VERSION:
        raise StoreError(
            f"run store schema version {version} was written by a newer fcons than this one "
            f"(understands {STORE_SCHEMA_VERSION}); upgrade rather than reading it as version "
            f"{STORE_SCHEMA_VERSION}"
        )
    if version < 2:
        meta["device_seconds_unattributed"] = float(meta.pop("device_seconds"))
        meta["device_seconds_attributed"] = 0.0
        meta["manifest_sync_seq"] = 0
        meta["manifest_sync_pending"] = None
        meta["is_mock"] = is_mock_run(str(meta["run_id"]))
        meta["store_schema_version"] = STORE_SCHEMA_VERSION
    return meta


def _uid_of(cache_key: CacheKey | str) -> str:
    return cache_key if isinstance(cache_key, str) else cache_key.uid


def _response_content_hash(row: Mapping[str, Any]) -> str:
    return config_hash(
        {k: v for k, v in row.items() if k not in VOLATILE_RESPONSE_FIELDS}, length=32
    )


def _trajectory_content_hash(row: Mapping[str, Any]) -> str:
    return config_hash(
        {k: v for k, v in row.items() if k not in VOLATILE_TRAJECTORY_FIELDS}, length=32
    )


def _trajectory_key_of(row: Mapping[str, Any]) -> tuple[str, str, int, str]:
    return (
        str(row["problem_uid"]),
        str(row["condition"]),
        int(row["sampling_seed"]),
        str(row.get("branch_id", "")),
    )
