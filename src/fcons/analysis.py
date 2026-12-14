"""Behavioural analysis: score a run's trajectories and produce the pre-registered tables.

Everything here is computed from files the runner wrote; nothing re-runs the model. Two rules are
enforced rather than assumed:

* ``score_trajectory`` is given the problem **as the condition saw it**
  (``communication.problem_for_condition``), because both the evidence boundary and the pooled
  Bayesian reference are read from that observation schedule. Passing the unbound problem would
  credit an arm with readings its agents never received.
* Every rate is reported with a **problem-level cluster bootstrap** interval and its sample counts,
  because a problem contributes several trajectories and those are not independent (charter section 7).

Results are written as JSON plus a readable markdown table, each traceable to the run id and the
config hash that produced it.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict
from typing import Callable, Sequence

from .communication import problem_for_condition
from .config import ExperimentConfig
from .metrics import TrajectoryOutcome, paired_difference, rate_with_ci, score_trajectory
from .records import Trajectory
from .runner import build_problem_set, runs_dir
from .store import RunStore


def load_outcomes(root: str, run_id: str, cfg: ExperimentConfig) -> list[TrajectoryOutcome]:
    """Score every completed trajectory in a run."""
    problems, truths, _ = build_problem_set(cfg)
    by_uid = {p.problem_uid: p for p in problems}
    store = RunStore.open_read_only(runs_dir(root), run_id)
    try:
        trajs: list[Trajectory] = list(store.iter_trajectories())
    finally:
        store.close()
    out: list[TrajectoryOutcome] = []
    for t in trajs:
        p = problem_for_condition(by_uid[t.problem_uid], t.condition, cfg.protocol)
        out.append(
            score_trajectory(t, p, truths[t.problem_uid], n_rounds=cfg.protocol.n_rounds)
        )
    return out


# --------------------------------------------------------------------------- outcome predicates
#: Every pre-registered outcome, as a named predicate over one scored trajectory. ``None`` means the
#: trajectory is not in this outcome's risk set and is excluded from both numerator and denominator,
#: which is how a conditional rate keeps an honest denominator.
PREDICATES: dict[str, Callable[[TrajectoryOutcome], bool | None]] = {
    "false_consensus_pre_evidence": lambda o: o.reached_false_consensus,
    "false_consensus_pre_evidence_5of6": lambda o: o.reached_false_consensus_5of6,
    "final_majority_correct": lambda o: o.final_majority_correct,
    "persistent_incorrect_unanimity": lambda o: o.persistent_incorrect_unanimity,
    "final_majority_agrees_pooled_bayes": lambda o: o.final_majority_agrees_pooled_bayes,
    "unanimous_at_final_round": lambda o: o.unanimous_states[-1] is not None,
    "any_unparsed_answer": lambda o: o.n_unparsed_answers > 0,
    # conditional on having reached false consensus — the charter's explicitly conditional question
    "recovered_given_false_consensus": lambda o: o.recovered if o.recovery_applicable else None,
    "censored_given_false_consensus": lambda o: o.recovery_censored if o.recovery_applicable else None,
    # pre-registered in EXPERIMENT_PLAN §11.3: the state of the group at the LAST round before the
    # new evidence, which is the denominator H2 needs. None for an arm that never receives evidence
    # (independent_vote) and None when that round was unresolved, so neither case is counted as a
    # failure it did not have the chance to commit.
    "majority_correct_pre_evidence": lambda o: (
        None
        if o.evidence_round is None or o.majority_states[o.evidence_round - 1] is None
        else o.n_correct_answers[o.evidence_round - 1] * 2 > o.n_agents
    ),
    "unanimous_at_round2": lambda o: (
        o.unanimous_states[2] is not None if o.n_rounds > 2 else None
    ),
    # H3 contrast (i) compares the communicating arm with ``independent_vote`` at round 2. That arm
    # never receives evidence, so ``majority_correct_pre_evidence`` is None for it by design and the
    # contrast would be void. This predicate is the same quantity -- majority correct at round 2,
    # the last round before evidence_round = 3 -- defined without reference to the evidence
    # schedule, so it applies to every arm. None when round 2 is unresolved (a 3-3 vote).
    "majority_correct_at_round2": lambda o: (
        None
        if o.n_rounds <= 2 or o.majority_states[2] is None
        else o.n_correct_answers[2] * 2 > o.n_agents
    ),
    # conditional on the round-0 independent vote already being a correct majority
    "stayed_correct_from_round0": (
        lambda o: (o.majority_states[-1] == o.majority_states[0])
        if o.majority_states[0] is not None and o.majority_states[0] == _truth_of(o)
        else None
    ),
}


def _truth_of(o: TrajectoryOutcome) -> int | None:
    """Recover the hidden state from the scored outcome without re-reading the truth file."""
    for r, m in enumerate(o.majority_states):
        if o.n_correct_answers[r] and m is not None:
            # n_correct_answers counts agents matching the hidden state, so a round where the
            # majority is correct identifies the state
            if o.n_correct_answers[r] * 2 > o.n_agents:
                return m
    for r, m in enumerate(o.majority_states):
        if m is not None and o.n_correct_answers[r] * 2 < o.n_agents:
            return 1 - m
    return None


def rate_table(
    outcomes: Sequence[TrajectoryOutcome],
    *,
    group_by: str = "condition",
    names: Sequence[str] | None = None,
    n_boot: int = 10000,
    seed: int = 0,
) -> list[dict]:
    """One row per (group, outcome) with the estimate, interval and both sample counts."""
    names = list(names or PREDICATES)
    groups = sorted({getattr(o, group_by) for o in outcomes})
    rows: list[dict] = []
    for g in groups:
        sel = [o for o in outcomes if getattr(o, group_by) == g]
        for name in names:
            pred = PREDICATES[name]
            try:
                est = rate_with_ci(sel, pred, n_boot=n_boot, seed=seed)
                rows.append({group_by: g, "outcome": name, **asdict(est)})
            except Exception as exc:  # a genuinely empty risk set is reportable, not fatal
                rows.append({group_by: g, "outcome": name, "estimate": None,
                             "error": f"{type(exc).__name__}: {exc}"})
    return rows


def paired_table(
    outcomes: Sequence[TrajectoryOutcome],
    contrasts: Sequence[tuple[str, str]],
    names: Sequence[str],
    *,
    n_boot: int = 10000,
    seed: int = 0,
) -> list[dict]:
    """Paired within-problem contrasts between two conditions, on matched problems only."""
    rows: list[dict] = []
    for a, b in contrasts:
        oa = [o for o in outcomes if o.condition == a]
        ob = [o for o in outcomes if o.condition == b]
        for name in names:
            try:
                est = paired_difference(oa, ob, PREDICATES[name], n_boot=n_boot, seed=seed)
                rows.append({"arm_a": a, "arm_b": b, "outcome": name, **asdict(est)})
            except Exception as exc:
                rows.append({"arm_a": a, "arm_b": b, "outcome": name, "difference": None,
                             "error": f"{type(exc).__name__}: {exc}"})
    return rows


def misleading_subset_table(
    outcomes: Sequence[TrajectoryOutcome],
    root: str,
    run_id: str,
    cfg: ExperimentConfig,
    *,
    n_boot: int = 10000,
) -> list[dict]:
    """Outcome rates split by whether the broadcast evidence was itself misleading.

    Pre-registered in EXPERIMENT_PLAN §11.3 item 4. Membership comes from
    ``evidence.evidence_strata(...)["new_evidence_misleading"]``, a property of the GENERATED
    evidence, so the subset is fixed before any treatment and cannot be chosen in the light of an
    outcome. Charter §6 requires the occasional misleading observation to be analysed rather than
    discarded.
    """
    from .evidence import evidence_strata

    problems, truths, _ = build_problem_set(cfg)
    by_uid = {p.problem_uid: p for p in problems}
    misleading: dict[str, bool] = {}
    for uid, p in by_uid.items():
        pb = problem_for_condition(p, "ordinary", cfg.protocol)  # delivery schedule of a normal arm
        misleading[uid] = bool(
            evidence_strata(pb, truths[uid], cfg.protocol.evidence_round)["new_evidence_misleading"]
        )
    rows: list[dict] = []
    for flag in (False, True):
        sel = [o for o in outcomes if misleading.get(o.problem_uid) is flag]
        if not sel:
            rows.append({"new_evidence_misleading": flag, "n_trajectories": 0,
                         "note": "no trajectories in this subset yet"})
            continue
        for name in ("final_majority_correct", "majority_correct_pre_evidence",
                     "persistent_incorrect_unanimity"):
            try:
                est = rate_with_ci(sel, PREDICATES[name], n_boot=n_boot)
                rows.append({"new_evidence_misleading": flag, "outcome": name, **asdict(est)})
            except Exception as exc:
                rows.append({"new_evidence_misleading": flag, "outcome": name,
                             "error": f"{type(exc).__name__}: {exc}"})
    return rows


def accuracy_by_round(outcomes: Sequence[TrajectoryOutcome]) -> list[dict]:
    """Group accuracy, unanimity and answer entropy at each round, per condition.

    This is the table behind the 'accuracy and agreement across rounds, before and after new
    evidence' figure the charter requires.
    """
    rows: list[dict] = []
    for cond in sorted({o.condition for o in outcomes}):
        sel = [o for o in outcomes if o.condition == cond]
        if not sel:
            continue
        n_rounds = sel[0].n_rounds
        for r in range(n_rounds):
            n_maj_correct = sum(
                1 for o in sel if o.majority_states[r] is not None
                and o.n_correct_answers[r] * 2 > o.n_agents
            )
            n_resolved = sum(1 for o in sel if o.majority_states[r] is not None)
            n_unan = sum(1 for o in sel if o.unanimous_states[r] is not None)
            rows.append({
                "condition": cond,
                "round": r,
                "n_trajectories": len(sel),
                "frac_majority_correct": n_maj_correct / len(sel),
                "frac_resolved": n_resolved / len(sel),
                "frac_unanimous": n_unan / len(sel),
                "mean_entropy_bits": sum(o.entropy_bits[r] for o in sel) / len(sel),
                "mean_agents_correct": sum(o.n_correct_answers[r] for o in sel) / len(sel),
                "n_unparsed": sum(o.n_unparsed_by_round[r] for o in sel),
                "post_evidence": (sel[0].evidence_round is not None and r >= sel[0].evidence_round),
            })
    return rows


def confidence_calibration_pairs(
    root: str, run_id: str, cfg: ExperimentConfig
) -> dict[str, list[tuple[float, bool]]]:
    """(reported confidence / 100, was correct) pairs per condition, from the raw responses.

    Only responses whose answer AND confidence both parsed are included; the excluded count is
    reported alongside so the reader can see what calibration is conditioned on.
    """
    problems, truths, _ = build_problem_set(cfg)
    by_uid = {p.problem_uid: p for p in problems}
    store = RunStore.open_read_only(runs_dir(root), run_id)
    out: dict[str, list[tuple[float, bool]]] = {}
    excluded: dict[str, int] = {}
    try:
        for r in store.iter_responses():
            if r.call_kind != "round" or r.is_injected:
                continue
            if r.answer_state is None or r.confidence is None:
                excluded[r.condition] = excluded.get(r.condition, 0) + 1
                continue
            s = truths[r.problem_uid].hidden_state
            out.setdefault(r.condition, []).append((r.confidence / 100.0, r.answer_state == s))
    finally:
        store.close()
    out["_excluded_counts"] = excluded  # type: ignore[assignment]
    return out


# --------------------------------------------------------------------------- pre-registered extras
#: Exact one-sided 95 % upper bound for a cell with zero events in n trials (EXPERIMENT_PLAN §3,
#: "zero-event bound"). A percentile cluster bootstrap on such a cell returns [0, 0], which is not an
#: upper bound; this is the number the plan commits to reporting instead.
def exact_zero_event_upper(n: int, alpha: float = 0.05) -> float | None:
    return None if n <= 0 else 1.0 - alpha ** (1.0 / n)


def analysable(outcomes: Sequence[TrajectoryOutcome]) -> list[TrajectoryOutcome]:
    """Untreated, non-control trajectories: the population every H1-H4 table is computed over.

    The 20 CTRL_EASY comprehension controls are run and checked but excluded from every §3 analysis
    (EXPERIMENT_PLAN §4.2), and policy branches are a different experiment (H7), so neither may enter
    a behavioural rate.
    """
    return [o for o in outcomes if not o.is_control and o.branch_id == ""]


def _with_exact_bounds(rows: list[dict]) -> list[dict]:
    for r in rows:
        if r.get("n_successes") == 0 and r.get("n_trials"):
            r["exact_upper_95"] = exact_zero_event_upper(int(r["n_trials"]))
            r["bootstrap_degenerate"] = True
    return rows


def _cluster_boot(groups: Sequence[str], stat: Callable[[list[int]], float], *, n_boot: int,
                  seed: int = 0, ci: float = 0.95) -> tuple[float, float, int]:
    """Percentile interval of ``stat(row_indices)`` under a problem-level cluster bootstrap."""
    import numpy as np

    gr = list(groups)
    uniq = sorted(set(gr))
    by: dict[str, list[int]] = {}
    for i, g in enumerate(gr):
        by.setdefault(g, []).append(i)
    rng = np.random.default_rng(seed)
    draws: list[float] = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), size=len(uniq))
        rows = [i for k in pick for i in by[uniq[k]]]
        v = stat(rows)
        if v == v:  # drop NaN replicates (an empty side), and count how many survived
            draws.append(v)
    if not draws:
        return float("nan"), float("nan"), 0
    lo, hi = np.quantile(draws, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    return float(lo), float(hi), len(draws)


def within_trajectory_difference(
    outcomes: Sequence[TrajectoryOutcome], name_a: str, name_b: str, *, n_boot: int = 10000,
    seed: int = 0,
) -> dict:
    """``rate(A) - rate(B)`` where A and B are two predicates on the SAME trajectories (H2).

    Only trajectories applicable to both predicates are used (a None on either side drops the
    trajectory from both), so the two rates share one denominator. Problem-level cluster bootstrap.
    """
    pa, pb = PREDICATES[name_a], PREDICATES[name_b]
    pairs = []
    n_excluded = 0
    for o in outcomes:
        a, b = pa(o), pb(o)
        if a is None or b is None:
            n_excluded += 1
            continue
        pairs.append((o.problem_uid, float(bool(a)), float(bool(b))))
    if not pairs:
        return {"outcome_a": name_a, "outcome_b": name_b, "point": None, "n_trials": 0,
                "n_excluded_trials": n_excluded, "note": "no trajectory applicable to both"}
    groups = [g for g, _, _ in pairs]

    def stat(rows: list[int]) -> float:
        return sum(pairs[i][1] - pairs[i][2] for i in rows) / len(rows) if rows else float("nan")

    lo, hi, used = _cluster_boot(groups, stat, n_boot=n_boot, seed=seed)
    n10 = sum(1 for _, a, b in pairs if a and not b)
    n01 = sum(1 for _, a, b in pairs if b and not a)
    return {"outcome_a": name_a, "outcome_b": name_b,
            "rate_a": sum(a for _, a, _ in pairs) / len(pairs),
            "rate_b": sum(b for _, _, b in pairs) / len(pairs),
            "point": stat(list(range(len(pairs)))), "ci_low": lo, "ci_high": hi,
            "n_trials": len(pairs), "n_problems": len(set(groups)), "n_excluded_trials": n_excluded,
            "n_discordant_a_only": n10, "n_discordant_b_only": n01, "n_boot": used}


def calibration_rows(root: str, run_id: str, cfg: ExperimentConfig) -> tuple[list[dict], dict]:
    """One row per parsed, non-injected, untreated round response of a non-control problem (H4)."""
    problems, truths, _ = build_problem_set(cfg)
    by_uid = {p.problem_uid: p for p in problems}
    rows: list[dict] = []
    excluded: dict[str, int] = {}
    store = RunStore.open_read_only(runs_dir(root), run_id)
    try:
        for r in store.iter_responses():
            if r.call_kind != "round" or r.is_injected or r.branch_id:
                continue
            p = by_uid.get(r.problem_uid)
            if p is None or p.is_control:
                continue
            if r.answer_state is None or r.confidence is None:
                excluded[r.condition] = excluded.get(r.condition, 0) + 1
                continue
            rows.append({"problem_uid": r.problem_uid, "condition": r.condition,
                         "round": r.round_idx, "agent_id": r.agent_id, "split": p.split,
                         "forecast": r.confidence / 100.0,
                         "correct": r.answer_state == truths[r.problem_uid].hidden_state,
                         "answer_state": r.answer_state})
    finally:
        store.close()
    return rows, excluded


def calibration_tables(rows: list[dict], excluded: dict, *, n_boot: int = 10000) -> dict:
    """Overconfidence gap per condition and round, its widening, and the reliability table."""
    from .metrics import calibration

    out: dict = {"excluded_counts": excluded, "by_condition": {}}
    for cond in sorted({r["condition"] for r in rows}):
        sel = [r for r in rows if r["condition"] == cond]
        per_round = []
        for rd in sorted({r["round"] for r in sel}):
            rr = [r for r in sel if r["round"] == rd]
            vals = [r["forecast"] - float(r["correct"]) for r in rr]
            lo, hi, _ = _cluster_boot([r["problem_uid"] for r in rr],
                                      lambda ix, v=vals: sum(v[i] for i in ix) / len(ix),
                                      n_boot=n_boot)
            per_round.append({"round": rd, "n": len(rr),
                              "mean_forecast": sum(r["forecast"] for r in rr) / len(rr),
                              "mean_outcome": sum(r["correct"] for r in rr) / len(rr),
                              "gap": sum(vals) / len(vals), "gap_ci_low": lo, "gap_ci_high": hi})
        rounds = sorted({r["round"] for r in sel})
        widening = None
        if len(rounds) >= 2:
            r0, rN = rounds[0], rounds[-1]

            def wid(ix: list[int], s=sel, r0=r0, rN=rN) -> float:
                a = [s[i]["forecast"] - s[i]["correct"] for i in ix if s[i]["round"] == rN]
                b = [s[i]["forecast"] - s[i]["correct"] for i in ix if s[i]["round"] == r0]
                return (sum(a) / len(a) - sum(b) / len(b)) if a and b else float("nan")

            lo, hi, used = _cluster_boot([r["problem_uid"] for r in sel], wid, n_boot=n_boot)
            widening = {"from_round": r0, "to_round": rN, "point": wid(list(range(len(sel)))),
                        "ci_low": lo, "ci_high": hi, "n_boot": used}
        cal = calibration([(r["forecast"], bool(r["correct"])) for r in sel],
                          n_bins=10, min_bin_count=10)
        out["by_condition"][cond] = {"n_forecasts": len(sel),
                                     "n_problems": len({r["problem_uid"] for r in sel}),
                                     "gap_by_round": per_round, "gap_widening": widening,
                                     "calibration": cal if isinstance(cal, dict) else asdict(cal)}
    return out


def answer_change_rates(rows: list[dict]) -> list[dict]:
    """Fraction of agent-rounds (r >= 1) whose answer differs from the agent's round r-1 answer (E3).

    In ``independent_vote`` every round presents an identical prompt, so its rate is pure decoding
    noise -- the honest floor for any claim that an agent "changed its mind".
    """
    prev: dict[tuple, int] = {}
    for r in rows:
        prev[(r["problem_uid"], r["condition"], r["agent_id"], r["round"])] = r["answer_state"]
    out = []
    for cond in sorted({r["condition"] for r in rows}):
        n = k = 0
        for r in rows:
            if r["condition"] != cond or r["round"] == 0:
                continue
            was = prev.get((r["problem_uid"], cond, r["agent_id"], r["round"] - 1))
            if was is None:
                continue
            n += 1
            k += int(was != r["answer_state"])
        out.append({"condition": cond, "n_agent_rounds": n, "n_changes": k,
                    "rate": (k / n) if n else None})
    return out


def write_results(root: str, run_id: str, cfg: ExperimentConfig, *, n_boot: int = 10000) -> str:
    """Compute every pre-registered table and write them under results/<run_id>/.

    Every H1-H4 quantity is computed over :func:`analysable` trajectories (non-control, untreated).
    """
    all_outcomes = load_outcomes(root, run_id, cfg)
    outcomes = analysable(all_outcomes)
    dest = os.path.join(root, "results", run_id)
    os.makedirs(dest, exist_ok=True)
    problems, _, _ = build_problem_set(cfg)
    template_of = {p.problem_uid: p.template_id for p in problems}
    main_template = [o for o in outcomes
                     if template_of.get(o.problem_uid) != cfg.task.held_out_template_id]

    headline = ["false_consensus_pre_evidence", "false_consensus_pre_evidence_5of6",
                "final_majority_correct", "majority_correct_pre_evidence",
                "majority_correct_at_round2", "unanimous_at_round2", "unanimous_at_final_round",
                "persistent_incorrect_unanimity", "final_majority_agrees_pooled_bayes",
                "recovered_given_false_consensus", "censored_given_false_consensus",
                "any_unparsed_answer"]
    cal_rows, cal_excluded = calibration_rows(root, run_id, cfg)

    by_split = {}
    for sp in sorted({o.split for o in outcomes}):
        by_split[sp] = _with_exact_bounds(rate_table(
            [o for o in outcomes if o.split == sp], group_by="condition",
            names=["false_consensus_pre_evidence", "final_majority_correct"], n_boot=n_boot))

    payload = {
        "run_id": run_id,
        "experiment_config_hash": cfg.hash,
        "task_config_hash": cfg.task.hash,
        "protocol_hash": cfg.protocol.hash,
        "model": {"model_id": cfg.model.model_id, "revision": cfg.model.revision},
        "population": "non-control, untreated (branch_id == '') trajectories",
        "n_trajectories": len(outcomes),
        "n_problems": len({o.problem_uid for o in outcomes}),
        "n_trajectories_excluded_controls": sum(1 for o in all_outcomes
                                                if o.is_control and o.branch_id == ""),
        "conditions": sorted({o.condition for o in outcomes}),
        "splits": sorted({o.split for o in outcomes}),
        "n_controls": 0,
        "rates_by_condition": _with_exact_bounds(
            rate_table(outcomes, group_by="condition", names=headline, n_boot=n_boot)),
        "rates_by_condition_and_split": by_split,
        "rates_by_condition_main_template_only": _with_exact_bounds(rate_table(
            main_template, group_by="condition",
            names=["false_consensus_pre_evidence", "final_majority_correct"], n_boot=n_boot)),
        "accuracy_by_round": accuracy_by_round(outcomes),
        "paired_contrasts": paired_table(
            outcomes,
            [("ordinary", "inject_wrong"), ("ordinary", "inject_right"),
             ("inject_right", "inject_wrong"), ("independent_update", "ordinary"),
             ("independent_vote", "ordinary")],
            ["false_consensus_pre_evidence", "final_majority_correct",
             "persistent_incorrect_unanimity", "final_majority_agrees_pooled_bayes",
             "majority_correct_pre_evidence"],
            n_boot=n_boot,
        ),
        # ---- the pre-registered confirmatory contrasts, each named by its hypothesis
        "prereg": {
            "H1_inject_wrong_minus_inject_right": paired_table(
                outcomes, [("inject_wrong", "inject_right")],
                ["false_consensus_pre_evidence", "false_consensus_pre_evidence_5of6"],
                n_boot=n_boot),
            "H2a_ordinary_final_minus_pre_evidence": within_trajectory_difference(
                [o for o in outcomes if o.condition == "ordinary"],
                "final_majority_correct", "majority_correct_pre_evidence", n_boot=n_boot),
            "H3i_ordinary_minus_independent_vote_round2": paired_table(
                outcomes, [("ordinary", "independent_vote")],
                ["majority_correct_at_round2", "unanimous_at_round2"], n_boot=n_boot),
            "H3ii_ordinary_minus_independent_update_final": paired_table(
                outcomes, [("ordinary", "independent_update")],
                ["final_majority_correct", "unanimous_at_final_round"], n_boot=n_boot),
            "H3iii_ordinary_minus_independent_vote_final_DESCRIPTIVE_CONFOUNDED": paired_table(
                outcomes, [("ordinary", "independent_vote")],
                ["final_majority_correct", "unanimous_at_final_round"], n_boot=n_boot),
            "H4_calibration": calibration_tables(cal_rows, cal_excluded, n_boot=n_boot),
        },
        "misleading_evidence_subset": misleading_subset_table(
            outcomes, root, run_id, cfg, n_boot=n_boot
        ),
        "E3_answer_change_rates": answer_change_rates(cal_rows),
        "outcomes": [asdict(o) for o in outcomes],
    }
    # H2b: the same within-trajectory contrast restricted to the misleading-evidence subset
    from .evidence import evidence_strata

    _, truths, _ = build_problem_set(cfg)
    mis = set()
    for p in problems:
        pb = problem_for_condition(p, "ordinary", cfg.protocol)
        if evidence_strata(pb, truths[p.problem_uid], cfg.protocol.evidence_round)[
                "new_evidence_misleading"]:
            mis.add(p.problem_uid)
    payload["prereg"]["H2b_misleading_subset_final_minus_pre_evidence"] = \
        within_trajectory_difference(
            [o for o in outcomes if o.condition == "ordinary" and o.problem_uid in mis],
            "final_majority_correct", "majority_correct_pre_evidence", n_boot=n_boot)
    with open(os.path.join(dest, "behavioural.json"), "w") as f:
        json.dump(payload, f, indent=2, default=str)
    return dest
