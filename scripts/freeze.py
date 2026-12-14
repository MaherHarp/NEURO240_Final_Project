#!/usr/bin/env python3
"""Freeze the pre-registration and record its hashes (charter §13, acceptance criterion AC-11).

    python3 scripts/freeze.py --check     # report what would be frozen; write nothing
    python3 scripts/freeze.py --apply     # write docs/FREEZE.md and runs/manifest.json -> frozen.*
    python3 scripts/freeze.py --verify    # re-check that nothing frozen has changed since

Charter §13: "Freeze the protocol, model configuration, splits, probes, thresholds, and analysis
scripts before running final testing. Record their hashes. Do not tune them to final results."

The point of hashing the *analysis source* and not only the configs is that a threshold or a metric
definition is as tunable as a protocol parameter. ``--verify`` is what lets the paper claim the test
split was scored by the code that was frozen before it was opened: if any hash moved, it says which
file and the claim is withdrawn rather than quietly rewritten.

Refusals, on purpose:
* it will not freeze while ``EXPERIMENT_PLAN.md`` is still a stub, because an empty
  pre-registration is not a pre-registration;
* it will not freeze if any test-split trajectory already exists, because then the split was not
  held out;
* ``--apply`` on an already-frozen manifest refuses unless ``--force`` is given, and records the
  reason as an amendment requirement.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

#: Source files whose content determines a reported number. Changing any of them after the freeze
#: invalidates the "not tuned to the test results" claim.
ANALYSIS_SOURCES = [
    "src/fcons/metrics.py",
    "src/fcons/analysis.py",
    "src/fcons/features.py",
    "src/fcons/probes.py",
    "src/fcons/probe_analysis.py",
    "src/fcons/interventions.py",
    "src/fcons/policy_analysis.py",
    "src/fcons/reporting.py",
    "scripts/final_pipeline.py",
]
PROTOCOL_SOURCES = [
    "src/fcons/task.py",
    "src/fcons/evidence.py",
    "src/fcons/prompts.py",
    "src/fcons/communication.py",
    "src/fcons/model.py",
    "src/fcons/config.py",
]
PLAN_FILES = ["EXPERIMENT_PLAN.md", "PROJECT_CHARTER.md"]


def sha(path: str) -> str:
    with open(os.path.join(ROOT, path), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:32]


def experiment_config():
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


def build_record(selections: dict | None) -> dict:
    from fcons.runner import build_problem_set

    cfg = experiment_config()
    problems, _, ps_hash = build_problem_set(cfg)
    from collections import Counter

    return {
        "frozen_at_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "experiment_config_hash": cfg.hash,
        "task_config_hash": cfg.task.hash,
        "protocol_hash": cfg.protocol.hash,
        "model_config_hash": cfg.model.hash,
        "model_id": cfg.model.model_id,
        "model_revision": cfg.model.revision,
        "problem_set_hash": ps_hash,
        "n_problems": len(problems),
        "split_sizes": dict(sorted(Counter(p.split for p in problems).items())),
        "split_salt": cfg.task.split_salt,
        "conditions": list(cfg.conditions),
        "config_hashes": {
            "analysis_sources": {p: sha(p) for p in ANALYSIS_SOURCES},
            "protocol_sources": {p: sha(p) for p in PROTOCOL_SOURCES},
            "plan_files": {p: sha(p) for p in PLAN_FILES},
        },
        "selections": selections or {},
    }


def test_split_touched() -> list[str]:
    """Any test-split trajectory that already exists means the split was not held out."""
    from fcons.runner import build_problem_set, runs_dir
    from fcons.store import RunStore

    cfg = experiment_config()
    problems, _, _ = build_problem_set(cfg)
    test_uids = {p.problem_uid for p in problems if p.split == "test"}
    hits: list[str] = []
    rd = runs_dir(ROOT)
    for name in sorted(os.listdir(rd)):
        d = os.path.join(rd, name)
        if not os.path.isfile(os.path.join(d, "trajectories.jsonl")):
            continue
        try:
            store = RunStore.open_read_only(rd, name)
        except Exception:
            continue
        try:
            for t in store.iter_trajectories():
                if t.problem_uid in test_uids:
                    hits.append(f"{name}:{t.problem_uid}:{t.condition}")
        finally:
            store.close()
    return hits


def plan_is_stub() -> str | None:
    p = os.path.join(ROOT, "EXPERIMENT_PLAN.md")
    if not os.path.exists(p):
        return "EXPERIMENT_PLAN.md does not exist"
    txt = open(p, encoding="utf-8").read()
    if len(txt) < 4000:
        return f"EXPERIMENT_PLAN.md is only {len(txt)} bytes; it is still a stub"
    if "*(pending" in txt or "pending AC-03" in txt:
        return "EXPERIMENT_PLAN.md still contains pending placeholders"
    return None


def write_markdown(rec: dict) -> str:
    lines = [
        "# FREEZE — pre-registration frozen before the held-out split was opened (AC-11)",
        "",
        f"**Frozen at:** {rec['frozen_at_utc']}",
        "",
        "Charter §13 requires the protocol, model configuration, splits, probes, thresholds and "
        "analysis scripts to be frozen, and their hashes recorded, **before** final testing, and "
        "not tuned to the final results. This file is that record. "
        "`python3 scripts/freeze.py --verify` re-checks every hash below; if one has moved it names "
        "the file, and any claim that the test split was scored by pre-registered code is withdrawn "
        "until a recorded amendment explains the change.",
        "",
        "## Configuration",
        "",
        "| item | value |",
        "|---|---|",
        f"| experiment config hash | `{rec['experiment_config_hash']}` |",
        f"| task config hash | `{rec['task_config_hash']}` |",
        f"| protocol hash | `{rec['protocol_hash']}` |",
        f"| model config hash | `{rec['model_config_hash']}` |",
        f"| model | `{rec['model_id']}` @ `{rec['model_revision']}` |",
        f"| problem set hash | `{rec['problem_set_hash']}` |",
        f"| problems | {rec['n_problems']} — {rec['split_sizes']} |",
        f"| split salt | `{rec['split_salt']}` |",
        f"| conditions | {', '.join(rec['conditions'])} |",
        "",
        "## Frozen source hashes",
        "",
        "Analysis code is hashed alongside the protocol because a metric definition or a threshold "
        "is exactly as tunable as a protocol parameter.",
        "",
        "| file | sha256 (first 32 hex) |",
        "|---|---|",
    ]
    for group in ("protocol_sources", "analysis_sources", "plan_files"):
        for path, h in rec["config_hashes"][group].items():
            lines.append(f"| `{path}` | `{h}` |")
    lines += ["", "## Frozen selections", ""]
    if rec["selections"]:
        lines.append("```json")
        lines.append(json.dumps(rec["selections"], indent=2))
        lines.append("```")
    else:
        lines.append("No probe layer, regularisation strength or policy threshold had been selected "
                     "at freeze time; whatever is selected afterwards is selected on the "
                     "**validation** split only and recorded here by a later `--apply`.")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true")
    g.add_argument("--apply", action="store_true")
    g.add_argument("--verify", action="store_true")
    ap.add_argument("--selections", default="", help="path to a JSON file of frozen selections")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    mp = os.path.join(ROOT, "runs", "manifest.json")
    with open(mp, encoding="utf-8") as f:
        man = json.load(f)

    if args.verify:
        frozen = man.get("frozen") or {}
        if not frozen.get("frozen_at_utc"):
            print("NOT FROZEN — nothing to verify")
            return 1
        rec = build_record(frozen.get("selections"))
        bad = []
        for k in ("experiment_config_hash", "task_config_hash", "protocol_hash",
                  "model_config_hash", "problem_set_hash"):
            if frozen.get(k) != rec[k]:
                bad.append(f"{k}: frozen {frozen.get(k)} -> now {rec[k]}")
        for group, files in rec["config_hashes"].items():
            for path, h in files.items():
                was = (frozen.get("config_hashes") or {}).get(group, {}).get(path)
                if was != h:
                    bad.append(f"{path}: frozen {was} -> now {h}")
        if bad:
            print(f"FREEZE VIOLATED — {len(bad)} item(s) changed since "
                  f"{frozen['frozen_at_utc']}:")
            for b in bad:
                print("  -", b)
            print("\nAny claim that the held-out split was scored by pre-registered code is "
                  "withdrawn until DECISIONS.md records an amendment explaining each change.")
            return 2
        print(f"FREEZE INTACT — every hash matches the freeze of {frozen['frozen_at_utc']}")
        return 0

    stub = plan_is_stub()
    touched = test_split_touched()
    print("pre-freeze checks")
    print(f"  EXPERIMENT_PLAN.md usable : {'NO — ' + stub if stub else 'yes'}")
    print(f"  test split still closed   : {'NO — ' + str(touched[:3]) if touched else 'yes'}")
    already = (man.get("frozen") or {}).get("frozen_at_utc")
    print(f"  already frozen            : {already or 'no'}")

    selections = {}
    if args.selections:
        with open(args.selections, encoding="utf-8") as f:
            selections = json.load(f)
    rec = build_record(selections)

    if args.check:
        print()
        print(write_markdown(rec))
        return 0

    problems = []
    if stub:
        problems.append(stub)
    if touched:
        problems.append(f"{len(touched)} test-split trajectories already exist")
    if already and not args.force:
        problems.append(f"already frozen at {already}; pass --force only with a recorded amendment")
    if problems:
        print("\nREFUSING TO FREEZE:")
        for p in problems:
            print("  -", p)
        return 1

    with open(os.path.join(ROOT, "docs", "FREEZE.md"), "w", encoding="utf-8") as f:
        f.write(write_markdown(rec))
    man["frozen"] = rec
    man["updated_utc"] = rec["frozen_at_utc"]
    tmp = mp + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(man, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, mp)
    print(f"\nFROZEN at {rec['frozen_at_utc']} — wrote docs/FREEZE.md and manifest.frozen")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
