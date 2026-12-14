"""Experiment integration: build a problem set, run trajectories, respect the budget, resume.

One coordinator owns this file (charter §3). It is the only place that decides what work exists, in
what order, and when to stop. Everything it does is idempotent: before each trajectory it asks the
store whether that trajectory is already complete, and before each model call ``TrajectoryRunner``
asks whether that exact response already exists. A killed process therefore loses at most the round
in flight.

Budget handling (charter §4): the runner checks the remaining device-hour budget before every
trajectory and stops **gracefully** — recording a ``budget_stop`` status and the exact resume
command — rather than overrunning the ceiling or silently raising it.
"""
from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass
from typing import Callable, Sequence

from .communication import (
    Cell,
    TrajectoryRunner,
    condition_spec,
    injection_assignment,
    wave_partition,
)
from .config import ExperimentConfig
from .store import BudgetExceededError, ManifestWriter, RunStore

#: Name of the run-output directory inside the project root. ``RunStore``/``ManifestWriter`` take
#: *this* directory as their ``root``; callers of ``run_experiment`` pass the PROJECT root and the
#: resolution happens here, in one place, so a caller cannot accidentally scatter run directories
#: across the repository (which is exactly what happened before this was centralized).
RUNS_DIRNAME = "runs"


def runs_dir(project_root: str) -> str:
    import os as _os

    return _os.path.join(project_root, RUNS_DIRNAME)
from .task import Problem, ProblemTruth, bind_protocol, generate_problem_set, problem_set_hash


@dataclass
class RunSummary:
    run_id: str
    n_trajectories_target: int
    n_trajectories_done: int
    n_trajectories_skipped_cached: int
    device_seconds: float
    n_model_calls: int
    n_repair_calls: int
    n_parse_failures: int
    stopped_early: str | None
    resume_command: str


def build_problem_set(cfg: ExperimentConfig) -> tuple[list[Problem], dict[str, ProblemTruth], str]:
    """Generate and bind the problem set for this experiment. Deterministic in the config."""
    problems, truths = generate_problem_set(cfg.task)
    problems = bind_protocol(problems, cfg.protocol.evidence_round)
    return problems, truths, problem_set_hash(problems)


#: How many problems advance through the rounds together in one model call. Measured on this
#: machine (docs/bench_batch.json): 24 contexts per call is 2.6x the throughput of 6, at 12.6 GiB
#: peak MPS memory of 36 GiB unified. Beyond 24 the gain is under 4% for another 2 GiB.
DEFAULT_WAVE_PROBLEMS = 4


def work_waves(
    cfg: ExperimentConfig,
    problems: Sequence[Problem],
    truths: dict[str, ProblemTruth],
    *,
    splits: Sequence[str] | None = None,
    include_controls: bool = True,
    limit_problems: int | None = None,
    wave_problems: int = DEFAULT_WAVE_PROBLEMS,
) -> list[list[Cell]]:
    """Every wave of cells this run is responsible for, in execution order.

    Ordered condition-major over problem-waves so an interrupted run leaves whole problems finished
    for the conditions it reached, rather than a thin slice of everything: a problem-level bootstrap
    stays usable on partial data. Waves are built from the SELECTED problem list in sorted uid order,
    and the selection is recorded in the run metadata, because the wave composition affects the
    sampled tokens (see ``fcons.communication.TrajectoryRunner``).
    """
    sel = [
        p
        for p in problems
        if (splits is None or p.split in splits) and (include_controls or not p.is_control)
    ]
    sel.sort(key=lambda p: p.problem_uid)
    if limit_problems is not None:
        sel = sel[:limit_problems]
    by_uid = {p.problem_uid: p for p in sel}
    waves = wave_partition([p.problem_uid for p in sel], wave_problems)

    out: list[list[Cell]] = []
    for cond in cfg.conditions:
        needs_truth = condition_spec(cond)["inject"] is not None
        for seed in cfg.sampling_seeds:
            for w in waves:
                out.append(
                    [
                        Cell(
                            problem=by_uid[u],
                            condition=cond,
                            sampling_seed=seed,
                            correct_state=truths[u].hidden_state if needs_truth else None,
                        )
                        for u in w
                    ]
                )
    return out


def run_experiment(
    cfg: ExperimentConfig,
    *,
    root: str,
    run_id: str,
    generate_fn: Callable,
    capture_activations: bool = True,
    model_identity,
    decode_hash: str,
    splits: Sequence[str] | None = None,
    include_controls: bool = True,
    limit_problems: int | None = None,
    budget_ceiling_hours: float | None = None,
    peer_history_rounds: int = 1,
    wave_problems: int = DEFAULT_WAVE_PROBLEMS,
    trim_cache_fn: Callable[[], None] | None = None,
    progress: Callable[[str], None] = print,
) -> RunSummary:
    """Execute (or resume) an experiment run, one wave at a time."""
    problems, truths, ps_hash = build_problem_set(cfg)
    waves = work_waves(
        cfg, problems, truths, splits=splits, include_controls=include_controls,
        limit_problems=limit_problems, wave_problems=wave_problems,
    )
    n_cells = sum(len(w) for w in waves)
    inj = injection_assignment(problems, cfg.protocol)

    rd = runs_dir(root)
    mw = ManifestWriter(rd)
    store = RunStore.open(rd, run_id, config=cfg, create=True)
    try:
        store.write_problems(problems, truths)
        mw.register_run(run_id, cfg.hash, str(store.responses_path.parent), status="running",
                        total_cells=n_cells)
        tr = TrajectoryRunner(
            store=store,
            protocol=cfg.protocol,
            model_cfg=cfg.model,
            model_identity=model_identity,
            generate_fn=generate_fn,
            capture_activations=capture_activations,
            decode_hash=decode_hash,
            task_config_hash=cfg.task.hash,
            run_id=run_id,
            peer_history_rounds=peer_history_rounds,
            injection_sources=inj,
            trim_cache_fn=trim_cache_fn,
        )

        done = skipped = calls = repairs = failures = 0
        secs = 0.0
        stopped: str | None = None

        for wi, wave in enumerate(waves):
            todo = [
                c for c in wave
                if not store.has_trajectory(c.problem.problem_uid, c.condition, c.sampling_seed,
                                            c.branch_id)
            ]
            skipped += len(wave) - len(todo)
            if not todo:
                continue

            # Charter section 4: refuse to START work we cannot afford to finish, rather than
            # discovering the overrun afterwards (which is what happened to the pilot, D-015).
            # The per-wave forecast uses this run's own measured rate once it has one.
            if budget_ceiling_hours is not None:
                rate = (secs / max(calls, 1)) if calls else 0.0
                projected = len(todo) * cfg.protocol.n_rounds * cfg.protocol.n_agents * rate / 3600.0
                try:
                    mw.assert_within_budget(projected)
                except BudgetExceededError as exc:
                    progress(f"  STOPPING: {exc}")
                    stopped = "budget_exhausted"
                    break

            trajs = tr.run_wave(todo)
            done += len(trajs)
            for t in trajs:
                secs += t.device_seconds
                calls += t.n_model_calls
                repairs += t.n_repair_calls
                failures += sum(int(r["n_parse_failures"]) for r in t.rounds)
            mw.update_run(run_id, completed_cells=done + skipped,
                          device_hours=round(secs / 3600.0, 6),
                          last_wave=wi)
            progress(
                f"  wave {wi + 1}/{len(waves)} [{done + skipped}/{n_cells} cells] "
                f"{todo[0].condition} | {secs / 60:.1f} min device | {calls} calls | "
                f"{failures} parse failures"
            )

        status = stopped or "complete"
        store.set_status(status)
        mw.update_run(
            run_id, status=status, completed_cells=done + skipped,
            device_hours=round(secs / 3600.0, 6), problem_set_hash=ps_hash,
            updated_utc=_dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        )
        resume = (
            f"cd {root} && .venv/bin/python -m fcons.cli --task-version {cfg.task.task_version} "
            f"--n-problems {cfg.task.n_problems} run --run-id {run_id}"
            + (f" --splits {','.join(splits)}" if splits else "")
            + (f" --limit-problems {limit_problems}" if limit_problems else "")
        )
        return RunSummary(
            run_id=run_id,
            n_trajectories_target=n_cells,
            n_trajectories_done=done,
            n_trajectories_skipped_cached=skipped,
            device_seconds=secs,
            n_model_calls=calls,
            n_repair_calls=repairs,
            n_parse_failures=failures,
            stopped_early=stopped,
            resume_command=resume,
        )
    finally:
        store.close()
