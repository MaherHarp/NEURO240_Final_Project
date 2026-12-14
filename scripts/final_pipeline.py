#!/usr/bin/env python3
"""The post-train+val stages of the main study, in the order EXPERIMENT_PLAN.md §11 makes binding.

    python scripts/final_pipeline.py select     # 1. validation-only selections -> selections.json
    python scripts/freeze.py --apply --selections results/main_v1/selections.json   # 2. freeze
    python -m fcons.cli ... run --run-id main_v1 --splits test                       # 3. test inference
    python scripts/final_pipeline.py test       # 4. every held-out analysis, incl. H7 branches

``select`` reads only train and validation rows. It chooses each probe target's capture layer on
validation and fits/calibrates the two trigger scorers (train fit, validation threshold at the
pre-registered 0.30 trajectory rate), and writes those choices to a JSON file that the freeze hashes.

``test`` refuses to run unless the freeze is intact. It re-fits the trigger scorers from train/val with
the same seeds and **asserts the thresholds equal the frozen ones** before any test score is computed,
so the policies evaluated on test are exactly the ones frozen. Probe layers come from the freeze
record, never from test.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

RUN_ID = "main_v1"


def cfg():
    from fcons.config import ExperimentConfig, ModelConfig, ProtocolConfig, TaskConfig

    return ExperimentConfig(
        experiment_id="main",
        task=TaskConfig(task_version="v1", n_problems=200, difficulty_id="D2_mid"),
        protocol=ProtocolConfig(),
        model=ModelConfig(max_new_tokens=96),
        conditions=("ordinary", "inject_wrong", "inject_right", "independent_vote",
                    "independent_update"),
        sampling_seeds=(0,),
        capture_activations=True,
    )


def _trigger_summary(fit: dict) -> dict:
    info = {k: v for k, v in fit.items() if k not in ("scorers", "dataset")}
    info["scorers"] = {k: {kk: vv for kk, vv in v.items() if kk != "probe"}
                       for k, v in fit.get("scorers", {}).items()}
    return info


def cmd_select(args) -> int:
    from fcons.policy_analysis import fit_trigger_scorers
    from fcons.probe_analysis import SECONDARY_TARGETS, TARGETS, write_probe_results

    c = cfg()
    man = json.load(open(os.path.join(ROOT, "runs", "manifest.json")))
    if (man.get("frozen") or {}).get("frozen_at_utc"):
        print("already frozen; selections are fixed. Nothing to do.")
        return 1
    print("probe targets — layer and C selection on VALIDATION (train fit, main template only)")
    p = write_probe_results(ROOT, RUN_ID, c, splits=("train", "val"), eval_split="val",
                            targets=TARGETS + SECONDARY_TARGETS, n_boot=args.n_boot)
    probes = json.load(open(p))["targets"]
    print("trigger scorers — fit on train, threshold calibrated on validation")
    fit = fit_trigger_scorers(ROOT, RUN_ID, c)
    sel = {
        "selected_on": "validation split only (EXPERIMENT_PLAN §6.3, §8.3, §9.4)",
        "probe_layers": {t: v.get("selected_layer") for t, v in probes.items()},
        "probe_C": {t: {fs: (v.get(fs) or {}).get("C") for fs in
                        ("activation_only", "behavioral", "behavioral+evidence",
                         "behavioral+activation", "behavioral+evidence+activation")}
                    for t, v in probes.items()},
        "trigger": {
            "target_rate": fit.get("target_rate"),
            "error": fit.get("error"),
            **{name: {"threshold": sc["threshold"], "C": sc["C"],
                      "calibrated_trajectory_rate_on_val": sc["calibrated_rate_on_val"]}
               for name, sc in fit.get("scorers", {}).items()},
        },
    }
    out = os.path.join(ROOT, "results", RUN_ID, "selections.json")
    with open(out, "w") as f:
        json.dump(sel, f, indent=2)
    with open(os.path.join(ROOT, "results", RUN_ID, "trigger_fit_val.json"), "w") as f:
        json.dump(_trigger_summary(fit), f, indent=2, default=str)
    print(json.dumps(sel, indent=2))
    print(f"\nwrote {out}\nnext: python scripts/freeze.py --apply --selections {out}")
    return 0


def _freeze_ok() -> dict:
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "freeze.py"), "--verify"],
                       capture_output=True, text=True)
    print(r.stdout.strip())
    if r.returncode != 0:
        sys.exit("freeze not intact; refusing to analyse the test split")
    man = json.load(open(os.path.join(ROOT, "runs", "manifest.json")))
    return man["frozen"]


def cmd_test(args) -> int:
    from fcons.analysis import write_results
    from fcons.policy_analysis import evaluate_policies, fit_trigger_scorers, write_policy_results
    from fcons.probe_analysis import SECONDARY_TARGETS, TARGETS, write_probe_results

    frozen = _freeze_ok()
    sel = frozen.get("selections") or {}
    c = cfg()
    stages = set(args.stages.split(","))

    if "behaviour" in stages:
        print("behavioural tables (H1–H4), all 180 analysable problems")
        write_results(ROOT, RUN_ID, c, n_boot=args.n_boot_rates)

    if "probes" in stages:
        print("probes on TEST with frozen layers (H5, H6)")
        write_probe_results(ROOT, RUN_ID, c, splits=("train", "val", "test"), eval_split="test",
                            allow_test=True, targets=TARGETS + SECONDARY_TARGETS,
                            frozen_layers=sel["probe_layers"], n_boot=args.n_boot)

    if "policies" in stages:
        print("trigger scorers — refit from train/val and checked against the freeze")
        fit = fit_trigger_scorers(ROOT, RUN_ID, c)
        for name, sc in fit["scorers"].items():
            want = sel["trigger"][name]["threshold"]
            if abs(sc["threshold"] - want) > 1e-9:
                sys.exit(f"{name}: refit threshold {sc['threshold']} != frozen {want}; refusing")
        print("  thresholds match the freeze")
        from fcons.model import FrozenModel

        fm = FrozenModel(c.model)
        ident = fm.load()
        pay = evaluate_policies(
            ROOT, RUN_ID, c, eval_split="test", fitted=fit, allow_test=True,
            generate_fn=lambda prompts, seed, cap: fm.generate(prompts, seed=seed, capture=cap),
            model_identity=ident, decode_hash=fm.decode_hash, n_boot=args.n_boot,
        )
        write_policy_results(ROOT, RUN_ID, c, pay, eval_split="test", n_boot=args.n_boot,
                             fitted_info=_trigger_summary(fit))

    if "figures" in stages:
        from fcons.reporting import build_all

        print(build_all(ROOT, RUN_ID))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("select")
    p.add_argument("--n-boot", type=int, default=2000)
    p.set_defaults(fn=cmd_select)
    p = sub.add_parser("test")
    p.add_argument("--stages", default="behaviour,probes,policies,figures")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--n-boot-rates", type=int, default=10000)
    p.set_defaults(fn=cmd_test)
    a = ap.parse_args()
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
