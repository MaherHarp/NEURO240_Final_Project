#!/usr/bin/env python3
"""EXPLORATORY (post-freeze): spread of the shuffled-label control across permutation seeds.

The frozen H5 control fits ONE shuffled-label probe per target (seed 0) and predicts its test AUC
within 0.02 of 0.50. On the test split it returned 0.588 (T1) and 0.530 (T2). This script refits the
same activation-only probe with labels permuted under 20 seeds to show how variable a single
shuffled fit is when labels are constant within an agent (T1) or a round (T2). It does not replace
the pre-registered control, which is reported as failed.

    python scripts/shuffled_null.py      # writes results/main_v1/shuffled_null.json
"""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
RUN = "main_v1"
SEEDS = list(range(20))


def main() -> int:
    import numpy as np

    from final_pipeline import cfg
    from fcons.probe_analysis import build_dataset
    from fcons.probes import evaluate, fit_probe

    c = cfg()
    sel = json.load(open(os.path.join(ROOT, "results", RUN, "selections.json")))
    out = {"label": "EXPLORATORY, post-freeze", "seeds": SEEDS, "targets": {}}
    for target in ("private_evidence_favours_first_displayed",
                   "peer_majority_favours_first_displayed", "answer_change"):
        ds = build_dataset(ROOT, RUN, c, target, splits=("train", "val", "test"), allow_test=True,
                           layer=sel["probe_layers"][target])
        held = np.asarray([i["template_id"] == c.task.held_out_template_id for i in ds.index])
        tr, ev = ds.mask("train") & ~held, ds.mask("test") & ~held
        C = sel["probe_C"][target]["activation_only"]
        aucs = []
        for s in SEEDS:
            pr = fit_probe(ds, "activation_only", train_mask=tr, C=C, shuffle_labels=True, seed=s)
            aucs.append(float(evaluate(pr, ds, ev)["auc"]))
        a = np.asarray(aucs)
        out["targets"][target] = {"aucs": aucs, "mean": float(a.mean()), "sd": float(a.std(ddof=1)),
                                  "min": float(a.min()), "max": float(a.max()),
                                  "n_within_0.02_of_0.5": int((abs(a - 0.5) <= 0.02).sum())}
        print(target, out["targets"][target]["mean"], out["targets"][target]["sd"],
              out["targets"][target]["min"], out["targets"][target]["max"], flush=True)
    with open(os.path.join(ROOT, "results", RUN, "shuffled_null.json"), "w") as f:
        json.dump(out, f, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
