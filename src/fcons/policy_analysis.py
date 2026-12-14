"""Intervention policies: scoring, budget matching, branch execution and cost accounting.

Charter §9 and §11, as re-scoped by AMD-01. Because the groups in this study do not reach false
consensus, "does an activation-informed trigger recover more groups?" has an empty risk set and is
**not evaluable**. What charter §11 also asks for *is* evaluable and becomes the Q3 result:

    "Evaluate whether interventions also disrupt justified consensus or reduce the benefit of
     helpful peer messages."

So the question here is: at matched expected call budgets, do the policies cost accuracy, and what do
they cost in calls, tokens and device seconds?

**The trigger's target.** A policy has to decide *when* a group needs help, using only what is
visible at the decision point. The target is therefore "this trajectory's final group majority will
be incorrect" — a property of the future, predicted from the present. Labels are used to fit and
calibrate the trigger on the development splits; at evaluation time the policy sees only the score.
No policy, and no reassessing agent, ever sees ground truth (charter §9).

**What differs between policies is only WHEN they fire.** The reassessor-selection rule, the
reassessment prompt, the fixed delivery protocol and the receiving agents are identical across
policies, so a policy cannot gain an advantage through whom it asks or how the answer is delivered.

**Cost is reported, not assumed.** Realized trigger rate, extra model calls, extra prompt and output
tokens, and extra device seconds are measured per policy from the response records.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict
from typing import Callable, Sequence

import numpy as np

from .activations import assemble
from .communication import Cell, TrajectoryRunner, injection_assignment, problem_for_condition
from .config import COMMUNICATING_CONDITIONS
from .config import ExperimentConfig
from .features import BEHAVIORAL_KEYS, behavioral_features, dict_block
from .interventions import (
    POLICIES,
    InterventionRecord,
    PolicySpec,
    calibrate_threshold,
    decide,
    eligible_rounds,
    realized_rate,
    select_reassessor,
)
from .metrics import score_trajectory
from .probes import fit_probe, grouped_cv_select_C
from .runner import build_problem_set, runs_dir
from .store import RunStore

#: The expected trigger rate the calibrated policies are matched to. Charter §9 requires "comparable
#: expected call budgets" for the behavioural and behavioural-plus-activation triggers, and a random
#: comparator matched to the realized rate using no outcome information.
DEFAULT_TARGET_RATE = 0.30


def _group_rows(
    root: str,
    run_id: str,
    cfg: ExperimentConfig,
    *,
    splits: Sequence[str],
    conditions: Sequence[str] = COMMUNICATING_CONDITIONS,
    allow_test: bool = False,
):
    """One row per (trajectory, eligible round): features before the round, and the outcome label.

    Activations are averaged over the six agents at that round, which is the group-level state the
    trigger is allowed to see. Features use only rounds strictly before the decision round.
    """
    if "test" in splits and not allow_test:
        raise PermissionError("the test split is closed until the pre-registration is frozen")
    problems, truths, _ = build_problem_set(cfg)
    by_uid = {p.problem_uid: p for p in problems}
    elig = eligible_rounds(cfg.protocol)

    store = RunStore.open_read_only(runs_dir(root), run_id)
    try:
        trajs = [t for t in store.iter_trajectories() if t.branch_id == ""]
        acts_by_cell: dict[tuple, dict[int, list[str]]] = {}
        for r in store.iter_responses():
            if r.call_kind != "round" or r.is_injected or r.activation_key is None or r.branch_id:
                continue
            k = (r.problem_uid, r.condition, r.sampling_seed)
            acts_by_cell.setdefault(k, {}).setdefault(r.round_idx, []).append(r.activation_key)

        rows: list[dict] = []
        for t in trajs:
            p0 = by_uid.get(t.problem_uid)
            if p0 is None or p0.split not in splits or t.condition not in conditions:
                continue
            if p0.is_control:
                continue  # comprehension controls are excluded from every §3 analysis
            pb = problem_for_condition(p0, t.condition, cfg.protocol)
            out = score_trajectory(t, pb, truths[t.problem_uid], n_rounds=cfg.protocol.n_rounds)
            if out.final_majority_correct is None:
                continue  # unresolved final round: not a usable trigger label
            label = int(not out.final_majority_correct)
            keys_by_round = acts_by_cell.get((t.problem_uid, t.condition, t.sampling_seed), {})
            for r in elig:
                before = [x for x in t.rounds if int(x["round_idx"]) < r]
                if not before:
                    continue
                ks = sorted(keys_by_round.get(r, []))
                if len(ks) != cfg.protocol.n_agents:
                    continue  # incomplete capture for this decision point
                rows.append({
                    "problem_uid": t.problem_uid, "condition": t.condition,
                    "sampling_seed": t.sampling_seed, "split": p0.split, "round": r,
                    "y": label, "act_keys": ks,
                    "beh": behavioral_features(before, r,
                                               evidence_round=cfg.protocol.evidence_round),
                    "outcome": out,
                })
        if not rows:
            raise ValueError(f"no trigger rows for run {run_id!r} over splits {list(splits)}")

        # group-mean activation per decision point, assembled in one pass
        flat = [k for row in rows for k in row["act_keys"]]
        fm = assemble(store, flat)
    finally:
        store.close()

    per = cfg.protocol.n_agents
    act = np.stack([fm.X[i * per:(i + 1) * per].mean(axis=0) for i in range(len(rows))], axis=0)
    return rows, act, fm.layers, fm.hidden_size


def fit_trigger_scorers(
    root: str,
    run_id: str,
    cfg: ExperimentConfig,
    *,
    train_splits: Sequence[str] = ("train",),
    calib_split: str = "val",
    target_rate: float = DEFAULT_TARGET_RATE,
    seed: int = 0,
    progress=print,
) -> dict:
    """Fit the behavioural and behavioural+activation triggers and calibrate both to one call rate.

    Returns the fitted scorers plus their thresholds. Both are calibrated to the SAME target expected
    rate on the calibration split, which is what makes their call budgets comparable (charter §9).
    """
    from .features import Dataset

    splits = tuple(train_splits) + (calib_split,)
    rows, act, layers, hidden = _group_rows(root, run_id, cfg, splits=splits)
    ds = Dataset(
        blocks={"behavioral": dict_block([r["beh"] for r in rows], BEHAVIORAL_KEYS),
                "activation": act.astype(np.float32)},
        block_names={"behavioral": list(BEHAVIORAL_KEYS), "activation": []},
        y=np.asarray([r["y"] for r in rows], dtype=int),
        groups=np.asarray([r["problem_uid"] for r in rows], dtype=object),
        splits=np.asarray([r["split"] for r in rows], dtype=object),
        index=[{k: r[k] for k in ("problem_uid", "condition", "sampling_seed", "round")}
               for r in rows],
        meta={"layers": list(layers), "hidden_size": hidden},
    )
    tr = np.isin(ds.splits, list(train_splits))
    cal = ds.splits == calib_split
    info: dict = {"n_rows": len(rows), "n_train": int(tr.sum()), "n_calib": int(cal.sum()),
                  "base_rate_train": float(ds.y[tr].mean()) if tr.sum() else None,
                  "target_rate": target_rate}
    if tr.sum() < 40 or len(set(ds.y[tr].tolist())) < 2:
        info["error"] = (f"cannot fit a trigger: {int(tr.sum())} training rows, "
                         f"{len(set(ds.y[tr].tolist()))} classes present. Reported as a limitation.")
        return info

    scorers: dict[str, dict] = {}
    for name, fs in (("behavioral", "behavioral"),
                     ("behavioral_plus_activation", "behavioral+activation")):
        C, _ = grouped_cv_select_C(ds, fs, train_mask=tr, seed=seed)
        probe = fit_probe(ds, fs, train_mask=tr, C=C, seed=seed)
        s_cal = probe.predict_proba(ds.X(*probe.blocks)[cal])
        # A policy fires at the FIRST eligible round whose score crosses the threshold, so a
        # trajectory fires iff its maximum score over eligible rounds does. The pre-registered budget
        # is a rate per TRAJECTORY (EXPERIMENT_PLAN §9.4), so the threshold is calibrated on the
        # per-trajectory maximum, not on individual decision points.
        traj_max: dict[tuple, float] = {}
        for row, val in zip([ds.index[i] for i in np.flatnonzero(cal)], s_cal):
            k = (row["problem_uid"], row["condition"], row["sampling_seed"])
            traj_max[k] = max(traj_max.get(k, float("-inf")), float(val))
        thr = calibrate_threshold(list(traj_max.values()), target_rate)
        realized = float(np.mean([v >= thr for v in traj_max.values()]))
        scorers[name] = {"probe": probe, "threshold": thr, "C": C,
                         "calibrated_rate_on_val": realized}
        progress(f"    {name:<28} C={C:<6} threshold={thr:.4f}  rate on {calib_split}={realized:.3f}")
    info["scorers"] = scorers
    info["dataset"] = ds
    info["target_rate"] = target_rate
    return info


def score_split(root: str, run_id: str, cfg: ExperimentConfig, fitted: dict, split: str, *,
                allow_test: bool = False) -> dict[tuple, dict[str, float]]:
    """Score every eligible decision point of ``split`` with the already-fitted trigger probes.

    The probes, their scalers/PCA and their thresholds were all fitted on train/val; this only
    applies them. Returns ``{(uid, condition, seed): {"<policy>@<round>": score}}``.
    """
    from .features import Dataset

    rows, act, layers, hidden = _group_rows(root, run_id, cfg, splits=(split,),
                                            allow_test=allow_test)
    ds = Dataset(
        blocks={"behavioral": dict_block([r["beh"] for r in rows], BEHAVIORAL_KEYS),
                "activation": act.astype(np.float32)},
        block_names={"behavioral": list(BEHAVIORAL_KEYS), "activation": []},
        y=np.asarray([r["y"] for r in rows], dtype=int),
        groups=np.asarray([r["problem_uid"] for r in rows], dtype=object),
        splits=np.asarray([r["split"] for r in rows], dtype=object),
        index=[{k: r[k] for k in ("problem_uid", "condition", "sampling_seed", "round")}
               for r in rows],
        meta={"layers": list(layers), "hidden_size": hidden},
    )
    out: dict[tuple, dict[str, float]] = {}
    for name, sc in fitted["scorers"].items():
        probe = sc["probe"]
        s = probe.predict_proba(ds.X(*probe.blocks))
        for row, val in zip(ds.index, s):
            k = (row["problem_uid"], row["condition"], row["sampling_seed"])
            out.setdefault(k, {})[f"{name}@{row['round']}"] = float(val)
    return out


def evaluate_policies(
    root: str,
    run_id: str,
    cfg: ExperimentConfig,
    *,
    eval_split: str,
    fitted: dict,
    generate_fn: Callable,
    model_identity,
    decode_hash: str,
    policies: Sequence[str] = POLICIES,
    seed: int = 0,
    n_boot: int = 2000,
    allow_test: bool = False,
    wave_size: int = 4,
    progress=print,
) -> dict:
    """Run every policy on every eligible held-out trajectory and account for effect and cost.

    Subset membership for the collateral-damage analysis (EXPERIMENT_PLAN H7) is computed from the
    UNTREATED recorded trajectory before any branch is generated, and returned alongside the results.
    """
    if eval_split == "test" and not allow_test:
        raise PermissionError("the test split is closed until the pre-registration is frozen")
    problems, truths, _ = build_problem_set(cfg)
    by_uid = {p.problem_uid: p for p in problems}
    inj = injection_assignment(problems, cfg.protocol)
    if "scorers" not in fitted:
        return {"error": fitted.get("error", "no fitted trigger available")}

    # scores for the evaluation split, from the probes fitted on train and thresholds set on val
    score_by = score_split(root, run_id, cfg, fitted, eval_split, allow_test=allow_test)

    store = RunStore.open(runs_dir(root), run_id, config=cfg, create=False)
    try:
        base = {
            (t.problem_uid, t.condition, t.sampling_seed): t
            for t in store.iter_trajectories()
            if t.branch_id == "" and t.condition in COMMUNICATING_CONDITIONS
            and by_uid.get(t.problem_uid) is not None
            and by_uid[t.problem_uid].split == eval_split
            and not by_uid[t.problem_uid].is_control
        }
        progress(f"  {len(base)} untreated held-out trajectories on split {eval_split!r}")
        if not base:
            return {"error": f"no untreated trajectories on split {eval_split!r}"}

        # ---- collateral-damage subsets, fixed from the untreated record BEFORE any branch runs.
        #      "Justified consensus" = unanimous on the hidden state at the first eligible trigger
        #      round, i.e. the group state every policy sees before it can act.
        first_elig = eligible_rounds(cfg.protocol)[0]
        subsets: dict[str, list[list]] = {"justified_consensus": [], "inject_right": [],
                                          "false_consensus_pre_evidence": []}
        for key, t in sorted(base.items()):
            pb = problem_for_condition(by_uid[key[0]], key[1], cfg.protocol)
            o = score_trajectory(t, pb, truths[key[0]], n_rounds=cfg.protocol.n_rounds)
            hs = truths[key[0]].hidden_state
            if o.unanimous_states[first_elig] is not None and o.unanimous_states[first_elig] == hs:
                subsets["justified_consensus"].append(list(key))
            if key[1] == "inject_right":
                subsets["inject_right"].append(list(key))
            if o.reached_false_consensus:
                subsets["false_consensus_pre_evidence"].append(list(key))
        progress("  subsets fixed before treatment: "
                 + ", ".join(f"{k}={len(v)}" for k, v in subsets.items()))

        runner = TrajectoryRunner(
            store=store, protocol=cfg.protocol, model_cfg=cfg.model,
            model_identity=model_identity, generate_fn=generate_fn,
            capture_activations=False,  # branches reuse the recorded prefix; no new probe features
            decode_hash=decode_hash, task_config_hash=cfg.task.hash, run_id=run_id,
            peer_history_rounds=cfg.protocol.peer_history_rounds, injection_sources=inj,
        )

        specs: dict[str, PolicySpec] = {
            "none": PolicySpec("none", "none"),
            "fixed_time": PolicySpec("fixed_time", "fixed"),
            "random_time": PolicySpec("random_time", "random"),
            "behavioral": PolicySpec("behavioral", "scored",
                                     threshold=fitted["scorers"]["behavioral"]["threshold"],
                                     target_rate=fitted["target_rate"]),
            "behavioral_plus_activation": PolicySpec(
                "behavioral_plus_activation", "scored",
                threshold=fitted["scorers"]["behavioral_plus_activation"]["threshold"],
                target_rate=fitted["target_rate"]),
        }

        results: dict[str, dict] = {}
        decisions_by_policy: dict[str, list] = {}
        records: list[InterventionRecord] = []

        def score_fn_for(name: str, key: tuple):
            def f(r: int, _before) -> float:
                return score_by.get(key, {}).get(f"{name}@{r}", float("-inf"))
            return f

        # --- first pass: the five declared policies
        for pname in [p for p in policies if p in specs]:
            spec = specs[pname]
            decs = []
            for key, t in sorted(base.items()):
                p0 = by_uid[key[0]]
                pb = problem_for_condition(p0, key[1], cfg.protocol)
                d = decide(spec, problem=pb, rounds=t.rounds, protocol=cfg.protocol,
                           score_fn=score_fn_for(pname, key) if spec.kind == "scored" else None,
                           sampling_seed=key[2])
                decs.append((key, t, d))
            decisions_by_policy[pname] = decs
            progress(f"  {pname:<28} realized rate {realized_rate([d for _,_,d in decs]):.3f}")

        # --- the random comparator, matched to the ACTIVATION policy's realized rate using no
        #     outcome information (charter §9)
        act_rate = realized_rate([d for _, _, d in decisions_by_policy.get(
            "behavioral_plus_activation", [])]) if "behavioral_plus_activation" in decisions_by_policy else None
        if "random_matched" in policies and act_rate is not None:
            spec = PolicySpec("random_matched", "random", target_rate=max(act_rate, 1e-6))
            decs = []
            for key, t in sorted(base.items()):
                pb = problem_for_condition(by_uid[key[0]], key[1], cfg.protocol)
                decs.append((key, t, decide(spec, problem=pb, rounds=t.rounds,
                                            protocol=cfg.protocol, sampling_seed=key[2])))
            decisions_by_policy["random_matched"] = decs
            progress(f"  {'random_matched':<28} realized rate "
                     f"{realized_rate([d for _,_,d in decs]):.3f} (matched to {act_rate:.3f})")

        # --- execute the branches, batched ``wave_size`` trajectories per model call
        for pname, decs in decisions_by_policy.items():
            outcome_by_key: dict[tuple, object] = {}
            fired = [(key, t, d) for key, t, d in decs if d.fires and pname != "none"]
            for key, t, d in decs:
                if not d.fires or pname == "none":
                    pb = problem_for_condition(by_uid[key[0]], key[1], cfg.protocol)
                    outcome_by_key[key] = score_trajectory(t, pb, truths[key[0]],
                                                           n_rounds=cfg.protocol.n_rounds)
                    records.append(InterventionRecord(
                        policy=pname, problem_uid=key[0], condition=key[1], sampling_seed=key[2],
                        branch_id="", fired=False, trigger_round=None, reassessor=None,
                        score=d.score, reason=d.reason))
            for w0 in range(0, len(fired), wave_size):
                chunk = fired[w0:w0 + wave_size]
                cells, prefixes, reass = [], {}, {}
                for ci, (key, t, d) in enumerate(chunk):
                    p0 = by_uid[key[0]]
                    pb = problem_for_condition(p0, key[1], cfg.protocol)
                    cells.append(Cell(p0, key[1], key[2], truths[key[0]].hidden_state,
                                      f"{pname}@{d.round_idx}"))
                    prefixes[ci] = [x for x in t.rounds
                                    if int(x["round_idx"]) <= int(d.round_idx or 0)]
                    by_r = {int(x["round_idx"]): x for x in t.rounds}
                    reass[ci] = (int(d.round_idx),
                                 d.reassessor or select_reassessor(by_r[int(d.round_idx)],
                                                                   pb.agent_ids))
                bts = runner.run_wave(cells, prefix_rounds=prefixes, reassessments=reass)
                for (key, t, d), bt, cell in zip(chunk, bts, cells):
                    pb = problem_for_condition(by_uid[key[0]], key[1], cfg.protocol)
                    outcome_by_key[key] = score_trajectory(bt, pb, truths[key[0]],
                                                           n_rounds=cfg.protocol.n_rounds)
                    iv = bt.intervention or {}
                    records.append(InterventionRecord(
                        policy=pname, problem_uid=key[0], condition=key[1], sampling_seed=key[2],
                        branch_id=cell.branch_id, fired=True, trigger_round=d.round_idx,
                        reassessor=iv.get("reassessor"), score=d.score, reason=d.reason,
                        reassessment_label=iv.get("answer_label"),
                        reassessment_confidence=iv.get("confidence"),
                        reassessment_state=iv.get("answer_state"),
                        n_extra_model_calls=bt.n_model_calls,
                        extra_device_seconds=bt.device_seconds))
                progress(f"    {pname}: {min(w0 + wave_size, len(fired))}/{len(fired)} branches")
            outcomes = [outcome_by_key[key] for key, _, _ in decs]
            n = len(decs)
            acc = [o.final_majority_correct for o in outcomes if o.final_majority_correct is not None]
            results[pname] = {
                "n_trajectories": n,
                "n_fired": len(fired),
                "realized_rate": len(fired) / max(n, 1),
                "final_accuracy": float(np.mean(acc)) if acc else None,
                "n_accuracy_resolved": len(acc),
                "outcomes": outcomes,
                "keys": [list(k) for k, _, _ in decs],
            }

        # --- cost, measured from the stored response records of each policy's branches
        branch_ids = {r.branch_id for r in records if r.fired}
        cost: dict[str, dict] = {}
        for r in store.iter_responses():
            if r.branch_id not in branch_ids:
                continue
            k = (r.problem_uid, r.condition, r.sampling_seed, r.branch_id)
            c = cost.setdefault(k, {"calls": 0, "prompt_tokens": 0, "output_tokens": 0,
                                    "device_seconds": 0.0})
            c["calls"] += 1
            c["prompt_tokens"] += int(r.n_prompt_tokens or 0)
            c["output_tokens"] += int(r.n_output_tokens or 0)
            c["device_seconds"] += float(r.device_seconds or 0.0)
        for rec in records:
            if rec.fired:
                c = cost.get((rec.problem_uid, rec.condition, rec.sampling_seed, rec.branch_id), {})
                rec.n_extra_model_calls = int(c.get("calls", rec.n_extra_model_calls))
                rec.n_extra_prompt_tokens = int(c.get("prompt_tokens", 0))
                rec.n_extra_output_tokens = int(c.get("output_tokens", 0))
                rec.extra_device_seconds = float(c.get("device_seconds", rec.extra_device_seconds))
        for pname, res in results.items():
            recs = [r for r in records if r.policy == pname]
            n = max(len(recs), 1)
            res["cost"] = {
                "extra_model_calls_total": sum(r.n_extra_model_calls for r in recs),
                "extra_prompt_tokens_total": sum(r.n_extra_prompt_tokens for r in recs),
                "extra_output_tokens_total": sum(r.n_extra_output_tokens for r in recs),
                "extra_device_seconds_total": sum(r.extra_device_seconds for r in recs),
                "extra_model_calls_per_trajectory": sum(r.n_extra_model_calls for r in recs) / n,
                "extra_device_seconds_per_trajectory": sum(r.extra_device_seconds for r in recs) / n,
                "activation_overhead_seconds": (
                    "not separately measurable: the trigger reads activations already captured in "
                    "the untreated run's prefill (D-013), so no extra forward pass is made"
                    if pname == "behavioral_plus_activation" else 0.0),
            }
        return {"results": results, "records": records, "base_n": len(base), "subsets": subsets}
    finally:
        store.close()


def write_policy_results(
    root: str, run_id: str, cfg: ExperimentConfig, payload: dict, *, eval_split: str,
    n_boot: int = 2000, seed: int = 0, fitted_info: dict | None = None,
) -> str:
    """Write results/<run_id>/policies.json with every pre-registered H7 contrast.

    Contrasts are ``policy - none`` (positive = the policy raised the rate), paired on problem.
    """
    from .analysis import PREDICATES, exact_zero_event_upper
    from .metrics import paired_difference

    dest = os.path.join(root, "results", run_id)
    os.makedirs(dest, exist_ok=True)
    path = os.path.join(dest, "policies.json" if eval_split == "test"
                        else f"policies_{eval_split}.json")
    if "error" in payload:
        with open(path, "w") as f:
            json.dump({"run_id": run_id, "eval_split": eval_split, "error": payload["error"]}, f,
                      indent=2)
        return path

    res = payload["results"]
    none = res.get("none", {})
    none_by_key = {tuple(k): o for k, o in zip(none.get("keys", []), none.get("outcomes", []))}
    subsets = {k: {tuple(x) for x in v} for k, v in payload.get("subsets", {}).items()}
    out: dict = {"run_id": run_id, "eval_split": eval_split,
                 "n_problems": len({k[0] for k in none_by_key}),
                 "n_trajectories": len(none_by_key),
                 "target_rate": DEFAULT_TARGET_RATE,
                 "subset_sizes": {k: len(v) for k, v in subsets.items()},
                 "subsets_fixed_before_treatment": {k: sorted(map(list, v))
                                                    for k, v in subsets.items()},
                 "trigger_fit": fitted_info or {},
                 "policies": {}}

    def contrast(keys: set | None, pol_by_key: dict, pred_name: str) -> dict:
        ks = [k for k in none_by_key if keys is None or k in keys]
        a = [pol_by_key[k] for k in ks]
        b = [none_by_key[k] for k in ks]
        if not ks:
            return {"n_trajectories": 0, "note": "empty subset"}
        try:
            d = paired_difference(a, b, PREDICATES[pred_name], n_boot=n_boot, seed=seed)
            return {"point": d.point, "ci_low": d.ci_low, "ci_high": d.ci_high,
                    "rate_policy": d.rate_a, "rate_none": d.rate_b,
                    "n_problems_matched": d.n_problems_matched, "n_trajectories": len(ks)}
        except Exception as exc:
            return {"point": None, "error": f"{type(exc).__name__}: {exc}", "n_trajectories": len(ks)}

    for pname, r in res.items():
        entry = {k: v for k, v in r.items() if k not in ("outcomes", "keys")}
        pol_by_key = {tuple(k): o for k, o in zip(r.get("keys", []), r.get("outcomes", []))}
        if pname != "none" and none_by_key:
            entry["delta_final_majority_correct"] = contrast(None, pol_by_key,
                                                             "final_majority_correct")
            entry["delta_persistent_incorrect_unanimity"] = contrast(
                None, pol_by_key, "persistent_incorrect_unanimity")
            for sname, keys in subsets.items():
                entry[f"delta_final_majority_correct__{sname}"] = contrast(
                    keys, pol_by_key, "final_majority_correct")
            # damage = correct under no intervention, incorrect under the policy
            flips_bad = flips_good = n_both = 0
            for k, o_none in none_by_key.items():
                o_pol = pol_by_key[k]
                a, b = o_none.final_majority_correct, o_pol.final_majority_correct
                if a is None or b is None:
                    continue
                n_both += 1
                flips_bad += int(a and not b)
                flips_good += int(b and not a)
            entry["flips"] = {"correct_to_incorrect": flips_bad, "incorrect_to_correct": flips_good,
                              "n_resolved_both": n_both,
                              "exact_upper_95_damage_rate_if_zero": (
                                  exact_zero_event_upper(n_both) if flips_bad == 0 else None)}
        out["policies"][pname] = entry
    out["intervention_records"] = [r.as_dict() for r in payload.get("records", [])]
    with open(path, "w") as f:
        json.dump(out, f, indent=2, default=str)
    return path
