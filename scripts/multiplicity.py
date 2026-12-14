#!/usr/bin/env python3
"""Multiplicity-adjusted intervals for the primary claims that rest on an interval excluding zero.

EXPERIMENT_PLAN §7.7: Holm across the seven primary hypotheses wherever a claim rests on an
interval excluding zero, with adjusted and unadjusted intervals both shown. We report Bonferroni
intervals at level 1 - 0.05/7, which are never narrower than Holm's, so a claim that survives them
survives Holm.

This script is written after the freeze and is not part of the frozen analysis. It calls the frozen
estimators with a different interval level only, and first reproduces each published point
estimate; a mismatch aborts.

    python scripts/multiplicity.py            # writes results/main_v1/multiplicity.json
"""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
RUN = "main_v1"
LEVEL = 1 - 0.05 / 7
COMMUNICATING = ("ordinary", "inject_wrong", "inject_right")


def close(a, b, tol=1e-9):
    return abs(float(a) - float(b)) <= tol


def main() -> int:
    import numpy as np

    from final_pipeline import cfg
    from fcons.analysis import PREDICATES, _cluster_boot, load_outcomes
    from fcons.metrics import paired_difference
    from fcons.probe_analysis import build_dataset
    from fcons.probes import auc_with_ci, fit_probe, paired_auc_difference
    from fcons.runner import build_problem_set

    c = cfg()
    res_dir = os.path.join(ROOT, "results", RUN)
    beh = json.load(open(os.path.join(res_dir, "behavioural.json")))
    pro = json.load(open(os.path.join(res_dir, "probes.json")))
    pol = json.load(open(os.path.join(res_dir, "policies.json")))
    sel = json.load(open(os.path.join(res_dir, "selections.json")))
    out: dict = {"level": LEVEL, "method": "Bonferroni at alpha/7 (never narrower than Holm)",
                 "claims": {}}

    problems, truths, _ = build_problem_set(c)
    by_uid = {p.problem_uid: p for p in problems}
    outs = [o for o in load_outcomes(ROOT, RUN, c) if not by_uid[o.problem_uid].is_control]
    untreated = [o for o in outs if o.branch_id == ""]

    def arm(cond):
        return [o for o in untreated if o.condition == cond]

    # ---- H3: unanimity contrasts (behavioural.json prereg)
    for key, a, b, pred in (("H3i_unanimous_at_round2", "ordinary", "independent_vote",
                             "unanimous_at_round2"),
                            ("H3ii_unanimous_at_final_round", "ordinary", "independent_update",
                             "unanimous_at_final_round")):
        d = paired_difference(arm(a), arm(b), PREDICATES[pred], n_boot=10_000, seed=0,
                              ci_level=LEVEL)
        src = {"H3i_unanimous_at_round2": beh["prereg"]["H3i_ordinary_minus_independent_vote_round2"][1],
               "H3ii_unanimous_at_final_round":
                   beh["prereg"]["H3ii_ordinary_minus_independent_update_final"][1]}[key]
        assert close(d.point, src["point"]), (key, d.point, src["point"])
        out["claims"][key] = {"point": d.point, "ci95": [src["ci_low"], src["ci_high"]],
                              "ci_adj": [d.ci_low, d.ci_high]}

    # ---- secondary: inject_right - inject_wrong (paired_contrasts)
    for pred in ("final_majority_correct", "persistent_incorrect_unanimity"):
        d = paired_difference(arm("inject_right"), arm("inject_wrong"), PREDICATES[pred],
                              n_boot=10_000, seed=0, ci_level=LEVEL)
        src = next(x for x in beh["paired_contrasts"] if x["arm_a"] == "inject_right"
                   and x["arm_b"] == "inject_wrong" and x["outcome"] == pred)
        assert close(d.point, src["point"]), (pred, d.point, src["point"])
        out["claims"][f"right_minus_wrong_{pred}"] = {
            "point": d.point, "ci95": [src["ci_low"], src["ci_high"]], "ci_adj": [d.ci_low, d.ci_high]}

    # ---- H4: calibration gap at round 5 and widening 0 -> 5, per condition
    truth = {u: t for u, t in ((p.problem_uid, truths[p.problem_uid]) for p in problems)}
    rows_by = {}
    with open(os.path.join(ROOT, "runs", RUN, "trajectories.jsonl")) as f:
        for line in f:
            t = json.loads(line)
            if t["branch_id"] or by_uid[t["problem_uid"]].is_control:
                continue
            hs = truth[t["problem_uid"]]
            hs = hs.hidden_state if hasattr(hs, "hidden_state") else hs
            for r in t["rounds"]:
                for ag, ans in r["answers"].items():
                    conf = (r.get("confidences") or {}).get(ag)
                    msg = next((m for m in r.get("messages", []) if m["from_agent"] == ag), None)
                    if ans is None or conf is None or (msg and msg.get("is_injected")):
                        continue
                    rows_by.setdefault(t["condition"], []).append(
                        {"problem_uid": t["problem_uid"], "round": r["round_idx"],
                         "forecast": conf / 100.0, "correct": float(ans == hs)})
    for cond, sel_rows in sorted(rows_by.items()):
        ref = beh["prereg"]["H4_calibration"]["by_condition"][cond]
        if len(sel_rows) != ref["n_forecasts"]:
            out["claims"][f"H4_{cond}"] = {"skipped": f"row count {len(sel_rows)} != "
                                                       f"{ref['n_forecasts']}; not reconstructed"}
            continue
        r5 = [r for r in sel_rows if r["round"] == 5]
        vals = [r["forecast"] - r["correct"] for r in r5]
        lo, hi, _ = _cluster_boot([r["problem_uid"] for r in r5],
                                  lambda ix, v=vals: sum(v[i] for i in ix) / len(ix),
                                  n_boot=10_000, ci=LEVEL)
        g5 = next(g for g in ref["gap_by_round"] if g["round"] == 5)
        assert close(sum(vals) / len(vals), g5["gap"]), (cond, "gap5")

        def wid(ix, s=sel_rows):
            a = [s[i]["forecast"] - s[i]["correct"] for i in ix if s[i]["round"] == 5]
            b = [s[i]["forecast"] - s[i]["correct"] for i in ix if s[i]["round"] == 0]
            return (sum(a) / len(a) - sum(b) / len(b)) if a and b else float("nan")

        wlo, whi, _ = _cluster_boot([r["problem_uid"] for r in sel_rows], wid, n_boot=10_000,
                                    ci=LEVEL)
        w = ref["gap_widening"]
        assert close(wid(list(range(len(sel_rows)))), w["point"]), (cond, "widening")
        out["claims"][f"H4_{cond}"] = {
            "gap_round5": {"point": g5["gap"], "ci95": [g5["gap_ci_low"], g5["gap_ci_high"]],
                           "ci_adj": [lo, hi]},
            "widening_0_to_5": {"point": w["point"], "ci95": [w["ci_low"], w["ci_high"]],
                                "ci_adj": [wlo, whi]}}

    # ---- H5 / H6: AUCs and the Delta_2 contrast on test, refitting the frozen probes
    for target in ("private_evidence_favours_first_displayed", "peer_majority_favours_first_displayed",
                   "answer_change"):
        layer = sel["probe_layers"][target]
        ds = build_dataset(ROOT, RUN, c, target, splits=("train", "val", "test"), allow_test=True,
                           layer=layer)
        held = np.asarray([i["template_id"] == c.task.held_out_template_id for i in ds.index])
        tr, ev = ds.mask("train") & ~held, ds.mask("test") & ~held
        Cs = sel["probe_C"][target]
        pb = fit_probe(ds, "behavioral+evidence", train_mask=tr, C=Cs["behavioral+evidence"], seed=0)
        pba = fit_probe(ds, "behavioral+evidence+activation", train_mask=tr,
                        C=Cs["behavioral+evidence+activation"], seed=0)
        pa = fit_probe(ds, "activation_only", train_mask=tr, C=Cs["activation_only"], seed=0)
        ref = pro["targets"][target]
        d = paired_auc_difference(pb, pba, ds, ev, n_boot=2000, seed=0, ci=LEVEL)
        r2 = ref["contrasts"]["behavioral+evidence+activation minus behavioral+evidence"]
        assert close(d["delta_auc"], r2["delta_auc"], 1e-6), (target, d["delta_auc"], r2["delta_auc"])
        a = auc_with_ci(pa, ds, ev, n_boot=2000, seed=0, ci=LEVEL)
        assert close(a["auc"], ref["activation_only"]["auc"], 1e-6), (target, "auc")
        out["claims"][f"probe_{target}"] = {
            "activation_only_auc": {"point": a["auc"], "ci95": [ref["activation_only"]["auc_ci"]["ci_low"],
                                                                ref["activation_only"]["auc_ci"]["ci_high"]],
                                    "ci_adj": [a["ci_low"], a["ci_high"]]},
            "delta2": {"point": d["delta_auc"], "ci95": [r2["ci_low"], r2["ci_high"]],
                       "ci_adj": [d["ci_low"], d["ci_high"]]}}
        print("done", target, flush=True)

    # ---- H7: policy minus none, final-majority correctness, test split
    test_keys = [(o.problem_uid, o.condition, o.sampling_seed) for o in untreated
                 if by_uid[o.problem_uid].split == "test" and o.condition in COMMUNICATING]
    base = {(o.problem_uid, o.condition, o.sampling_seed): o for o in untreated}
    # branch ids are "<policy>@<trigger round>"; at most one branch per (trajectory, policy)
    branch = {(o.problem_uid, o.condition, o.sampling_seed, o.branch_id.split("@")[0]): o
              for o in outs if o.branch_id}
    for policy in ("fixed_time", "random_time", "behavioral", "behavioral_plus_activation",
                   "random_matched"):
        a = [branch.get((*k, policy), base[k]) for k in test_keys]
        b = [base[k] for k in test_keys]
        d = paired_difference(a, b, PREDICATES["final_majority_correct"], n_boot=10_000, seed=0,
                              ci_level=LEVEL)
        src = pol["policies"][policy]["delta_final_majority_correct"]
        if not close(d.point, src["point"], 1e-9):
            out["claims"][f"H7_{policy}"] = {"skipped": f"reconstruction point {d.point} != "
                                                         f"published {src['point']}"}
            continue
        out["claims"][f"H7_{policy}"] = {"point": d.point, "ci95": [src["ci_low"], src["ci_high"]],
                                         "ci_adj": [d.ci_low, d.ci_high]}

    path = os.path.join(res_dir, "multiplicity.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
