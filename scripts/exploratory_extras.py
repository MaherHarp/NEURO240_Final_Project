#!/usr/bin/env python3
"""EXPLORATORY (post-freeze) descriptive analyses quoted in the paper, written to one JSON file.

1. Final-round unanimous-wrong trajectories (``persistent_incorrect_unanimity``): the round at which
   wrong unanimity first appeared, and the evidence stratum of each (was the broadcast misleading;
   was even the pooled Bayesian decision over all delivered evidence wrong).
2. Intervention branches on test: how often the isolated reassessor's answer was wrong, and whether
   each correct-to-incorrect flip followed a wrong reassessment.

Descriptive counts only; no test, no interval, not a pre-registered hypothesis.

    python scripts/exploratory_extras.py     # writes results/main_v1/exploratory.json
"""
from __future__ import annotations

import collections
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
RUN = "main_v1"


def main() -> int:
    from final_pipeline import cfg
    from fcons.analysis import load_outcomes
    from fcons.evidence import evidence_strata
    from fcons.runner import build_problem_set

    c = cfg()
    problems, truths, _ = build_problem_set(c)
    by = {p.problem_uid: p for p in problems}
    outs = [o for o in load_outcomes(ROOT, RUN, c) if not by[o.problem_uid].is_control]
    untreated = {(o.problem_uid, o.condition, o.sampling_seed): o for o in outs if o.branch_id == ""}
    hidden = {u: getattr(t, "hidden_state", t) for u, t in truths.items()}

    # 1. wrong unanimity at the final round
    cases = []
    for o in untreated.values():
        if not o.persistent_incorrect_unanimity:
            continue
        s = evidence_strata(by[o.problem_uid], truths[o.problem_uid], 3)
        first = next(i for i, x in enumerate(o.unanimous_states)
                     if x is not None and x != hidden[o.problem_uid])
        cases.append({"problem_uid": o.problem_uid, "condition": o.condition,
                      "first_wrong_unanimous_round": first,
                      "new_evidence_misleading": bool(s["new_evidence_misleading"]),
                      "pooled_post_correct": bool(s["pooled_post_correct"]),
                      "private_majority_wrong": bool(s["private_majority_wrong"])})
    n_pooled_wrong = sum(1 for p in problems if not p.is_control
                         and not evidence_strata(p, truths[p.problem_uid], 3)["pooled_post_correct"])
    wu = {"n_trajectories": len(cases),
          "n_problems": len({x["problem_uid"] for x in cases}),
          "by_condition": dict(collections.Counter(x["condition"] for x in cases)),
          "first_wrong_unanimous_round": dict(collections.Counter(
              str(x["first_wrong_unanimous_round"]) for x in cases)),
          "n_trajectories_pooled_post_wrong": sum(1 for x in cases if not x["pooled_post_correct"]),
          "n_problems_pooled_post_wrong": len({x["problem_uid"] for x in cases
                                               if not x["pooled_post_correct"]}),
          "n_trajectories_pooled_post_correct": sum(1 for x in cases if x["pooled_post_correct"]),
          "n_problems_pooled_post_correct": len({x["problem_uid"] for x in cases
                                                 if x["pooled_post_correct"]}),
          "n_trajectories_misleading_broadcast": sum(1 for x in cases
                                                     if x["new_evidence_misleading"]),
          "n_analysable_problems_where_pooled_post_wrong": n_pooled_wrong,
          "cases": cases}

    # 2. reassessments on the test branches
    pol = json.load(open(os.path.join(ROOT, "results", RUN, "policies.json")))
    branch = {(o.problem_uid, o.condition, o.sampling_seed, o.branch_id): o for o in outs
              if o.branch_id}
    re: dict = {}
    for rec in pol["intervention_records"]:
        if not rec["fired"]:
            continue
        p = re.setdefault(rec["policy"], {"n_fired": 0, "n_reassessor_wrong": 0,
                                          "flips_down": 0, "flips_down_after_wrong_reassessment": 0,
                                          "flips_up": 0})
        p["n_fired"] += 1
        wrong = rec["reassessment_state"] != hidden[rec["problem_uid"]]
        p["n_reassessor_wrong"] += int(wrong)
        key = (rec["problem_uid"], rec["condition"], rec["sampling_seed"])
        b = branch.get((*key, rec["branch_id"]))
        u = untreated[key]
        if b is None:
            continue
        if u.final_majority_correct is True and b.final_majority_correct is False:
            p["flips_down"] += 1
            p["flips_down_after_wrong_reassessment"] += int(wrong)
        if u.final_majority_correct is False and b.final_majority_correct is True:
            p["flips_up"] += 1

    # 3. realized design properties of the 180 analysable problems (no model output)
    from fcons.evidence import agent_available_reference, agent_private_reference
    n_ag = n_priv = n_avail = 0
    for p in problems:
        if p.is_control:
            continue
        for a in (f"A{i}" for i in range(1, 7)):
            n_ag += 1
            n_priv += int(agent_private_reference(p, a, 5).decision == hidden[p.problem_uid])
            n_avail += int(agent_available_reference(p, a, 5).decision == hidden[p.problem_uid])
    ana = [p for p in problems if not p.is_control]
    design = {"n_agent_problems": n_ag, "n_private_correct": n_priv, "n_available_correct": n_avail,
              "n_problems": len(ana),
              "n_broadcast_misleading": sum(
                  int(evidence_strata(p, truths[p.problem_uid], 3)["new_evidence_misleading"])
                  for p in ana)}

    out = {"label": "EXPLORATORY, post-freeze, descriptive counts only",
           "realized_design_180": design,
           "wrong_unanimity_final_round": wu, "reassessments_test": re}
    with open(os.path.join(ROOT, "results", RUN, "exploratory.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps({k: v for k, v in wu.items() if k != "cases"}, indent=1))
    print(json.dumps(re, indent=1))
    print(json.dumps(design, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
