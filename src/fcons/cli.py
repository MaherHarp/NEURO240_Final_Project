"""Command-line entry points.

    python -m fcons.cli gen-task     [--n 200] [--out configs/problems]
    python -m fcons.cli model-check                      # AC-09 real-model integration check
    python -m fcons.cli smoke        --run-id mock_smoke  # CPU end-to-end with the mock backend
    python -m fcons.cli run          --run-id <id> [--splits train,val] [--limit-problems N]
    python -m fcons.cli status       [--run-id <id>]
    python -m fcons.cli budget
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _cfg(args) -> "ExperimentConfig":
    from .config import ExperimentConfig, ModelConfig, ProtocolConfig, TaskConfig

    return ExperimentConfig(
        experiment_id=args.experiment_id,
        task=TaskConfig(
            task_version=args.task_version,
            n_problems=args.n_problems,
            difficulty_id=args.difficulty,
        ),
        protocol=ProtocolConfig(),
        model=ModelConfig(max_new_tokens=args.max_new_tokens),
        conditions=tuple(args.conditions.split(",")),
        sampling_seeds=tuple(int(x) for x in args.sampling_seeds.split(",")),
        capture_activations=not args.no_activations,
    )


# ------------------------------------------------------------------------------------- gen-task
def cmd_gen_task(args) -> int:
    from collections import Counter

    from .evidence import evidence_strata
    from .runner import build_problem_set

    cfg = _cfg(args)
    problems, truths, ps_hash = build_problem_set(cfg)
    print(f"problem set hash : {ps_hash}")
    print(f"task config hash : {cfg.task.hash}")
    print(f"n problems       : {len(problems)}")
    print(f"splits           : {dict(sorted(Counter(p.split for p in problems).items()))}")
    print(f"controls         : {dict(Counter(p.is_control for p in problems))}")
    print(f"templates        : {dict(sorted(Counter(p.template_id for p in problems).items()))}")
    print(
        f"state x split    : "
        f"{dict(sorted(Counter((p.split, truths[p.problem_uid].hidden_state) for p in problems).items()))}"
    )
    S = [evidence_strata(p, truths[p.problem_uid], cfg.protocol.evidence_round) for p in problems]
    n = len(S)
    print(f"pooled pre-evidence Bayes correct : {sum(s['pooled_pre_correct'] for s in S) / n:.3f}")
    print(f"pooled post-evidence Bayes correct: {sum(s['pooled_post_correct'] for s in S) / n:.3f}")
    print(f"most agents' private evid. wrong  : {sum(s['private_majority_wrong'] for s in S) / n:.3f}")
    print(f"new evidence misleading           : {sum(s['new_evidence_misleading'] for s in S) / n:.3f}")
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out + ".problems.jsonl", "w") as f:
            for p in problems:
                f.write(json.dumps(p.as_dict()) + "\n")
        with open(args.out + ".truth.jsonl", "w") as f:
            for u, t in sorted(truths.items()):
                f.write(json.dumps(t.as_dict()) + "\n")
        print(f"wrote {args.out}.problems.jsonl and {args.out}.truth.jsonl")
    return 0


# ---------------------------------------------------------------------------------- model-check
def cmd_model_check(args) -> int:
    """AC-09: model loading, token alignment, parsing, activation capture, hook non-interference."""
    from .model_check import run_model_check

    return run_model_check(ROOT, _cfg(args), out_path=os.path.join(ROOT, "docs", "MODEL_CHECK.md"))


# ---------------------------------------------------------------------------------------- smoke
def cmd_smoke(args) -> int:
    from .mock import MockBackend, assert_mock_run_id
    from .runner import run_experiment

    assert_mock_run_id(args.run_id)
    cfg = _cfg(args)
    be = MockBackend()
    s = run_experiment(
        cfg,
        root=ROOT,
        run_id=args.run_id,
        generate_fn=be.generate,
        capture_activations=cfg.capture_activations,
        model_identity=be.identity,
        decode_hash=be.decode_hash,
        splits=args.splits.split(",") if args.splits else None,
        limit_problems=args.limit_problems,
        peer_history_rounds=cfg.protocol.peer_history_rounds,
        wave_problems=args.wave_problems,
    )
    print(json.dumps(s.__dict__, indent=2))
    return 0


# ------------------------------------------------------------------------------------------ run
def _mps_trim() -> None:
    """Release the MPS kernel graph cache between waves.

    The Metal backend compiles a kernel per unique tensor shape and keeps them in a cache with no
    eviction policy, so a long run over variable-length prompts grows it without bound.
    """
    import torch

    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def cmd_run(args) -> int:
    from .model import FrozenModel
    from .runner import run_experiment

    cfg = _cfg(args)
    if args.run_id.startswith("mock_"):
        sys.exit("a real-model run id must not start with 'mock_'")
    fm = FrozenModel(cfg.model)
    ident = fm.load()
    print(f"loaded {ident.model_id}@{ident.revision[:12]} | {ident.n_hidden_layers} layers | "
          f"hidden {ident.hidden_size} | capture layers {ident.capture_layers}")
    s = run_experiment(
        cfg,
        root=ROOT,
        run_id=args.run_id,
        generate_fn=lambda prompts, seed, cap: fm.generate(prompts, seed=seed, capture=cap),
        capture_activations=cfg.capture_activations,
        model_identity=ident,
        decode_hash=fm.decode_hash,
        splits=args.splits.split(",") if args.splits else None,
        limit_problems=args.limit_problems,
        budget_ceiling_hours=args.budget_ceiling,
        peer_history_rounds=cfg.protocol.peer_history_rounds,
    )
    print(json.dumps(s.__dict__, indent=2))
    return 0


# --------------------------------------------------------------------------------------- status
def cmd_status(args) -> int:
    from .runner import runs_dir
    from .store import ManifestWriter, RunStore

    mw = ManifestWriter(runs_dir(ROOT), create=False)
    doc = mw.read()
    b = doc.get("budget", {})
    print(f"budget: spent {b.get('spent_device_hours', 0):.3f} / ceiling "
          f"{b.get('ceiling_device_hours', 0)} device-h | remaining {mw.budget_remaining():.3f}")
    print(f"frozen: {doc.get('frozen', {}).get('frozen_at_utc') or 'NO'}")
    for r in doc.get("runs", []):
        if args.run_id and r.get("run_id") != args.run_id:
            continue
        print(f"  {r.get('run_id')}: {r.get('status')} "
              f"{r.get('completed_cells')}/{r.get('total_cells')} cells, "
              f"{r.get('device_hours', 0)} device-h -> {r.get('output_dir')}")
    if args.run_id:
        st = RunStore.open_read_only(runs_dir(ROOT), args.run_id)
        try:
            print(json.dumps(st.stats(), indent=2))
            print("checkpoint:", json.dumps(st.get_checkpoint(), indent=2))
        finally:
            st.close()
    return 0


def cmd_analyze(args) -> int:
    from .analysis import write_results

    cfg = _cfg(args)
    dest = write_results(ROOT, args.run_id, cfg, n_boot=args.n_boot)
    with open(os.path.join(dest, "behavioural.json")) as f:
        d = json.load(f)
    print(f"scored {d['n_trajectories']} trajectories over {d['n_problems']} problems "
          f"({', '.join(d['conditions'])})")
    print(f"wrote {dest}/behavioural.json\n")
    print(f"{'condition':<18}{'outcome':<38}{'rate':>7}{'95% CI':>16}{'k/n':>9}{'nprob':>6}  note")
    for r in d["rates_by_condition"]:
        if r.get("point") is None:
            print(f"{r['condition']:<18}{r['outcome']:<38}{'--':>7}  {str(r.get('error'))[:60]}")
            continue
        ci = f"[{r['ci_low']:.2f},{r['ci_high']:.2f}]"
        kn = f"{r['n_successes']}/{r['n_trials']}"
        print(f"{r['condition']:<18}{r['outcome']:<38}{r['point']:>7.3f}{ci:>16}{kn:>9}"
              f"{r['n_problems']:>6}  {(r.get('note') or '')[:44]}")
    print()
    print(f"{'contrast':<34}{'outcome':<38}{'diff':>8}{'95% CI':>16}{'matched':>9}")
    for r in d.get("paired_contrasts", []):
        if r.get("point") is None:
            continue
        ci = f"[{r['ci_low']:+.2f},{r['ci_high']:+.2f}]"
        print(f"{r['arm_a'] + ' vs ' + r['arm_b']:<34}{r['outcome']:<38}{r['point']:>+8.3f}{ci:>16}"
              f"{r['n_problems_matched']:>9}")
    return 0


def cmd_figures(args) -> int:
    from .reporting import build_all

    out = build_all(ROOT, args.run_id)
    for k, v in out.items():
        print(f"  {k:16s} {v or 'SKIPPED — that experiment has not produced results'}")
    return 0


def cmd_budget(args) -> int:
    from .runner import runs_dir
    from .store import ManifestWriter

    print(json.dumps(ManifestWriter(runs_dir(ROOT), create=False).read().get("budget"), indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="fcons")
    ap.add_argument("--experiment-id", default="main")
    ap.add_argument("--n-problems", type=int, default=200)
    # A separate task_version gives the pilot a DISJOINT problem set from the main study, so the
    # ~200 non-pilot problems really are non-pilot (charter §13). It also changes the task config
    # hash, so no pilot response can ever be served from cache to a main-study cell.
    ap.add_argument("--task-version", default="v1")
    ap.add_argument("--difficulty", default="D2_mid")
    ap.add_argument("--conditions", default="ordinary,inject_wrong,inject_right")
    ap.add_argument("--sampling-seeds", default="0")
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--no-activations", action="store_true")
    ap.add_argument("--wave-problems", type=int, default=4,
                    help="problems advanced in lockstep per model call (4 x 6 agents = 24 contexts)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("gen-task"); p.add_argument("--out", default=""); p.set_defaults(fn=cmd_gen_task)
    p = sub.add_parser("model-check"); p.set_defaults(fn=cmd_model_check)
    for name, fn in (("smoke", cmd_smoke), ("run", cmd_run)):
        p = sub.add_parser(name)
        p.add_argument("--run-id", required=True)
        p.add_argument("--splits", default="")
        p.add_argument("--limit-problems", type=int, default=None)
        p.add_argument("--budget-ceiling", type=float, default=24.0)
        p.set_defaults(fn=fn)
    p = sub.add_parser("status"); p.add_argument("--run-id", default=""); p.set_defaults(fn=cmd_status)
    p = sub.add_parser("analyze")
    p.add_argument("--run-id", required=True)
    p.add_argument("--n-boot", type=int, default=10000)
    p.set_defaults(fn=cmd_analyze)
    p = sub.add_parser("figures")
    p.add_argument("--run-id", required=True)
    p.set_defaults(fn=cmd_figures)
    p = sub.add_parser("budget"); p.set_defaults(fn=cmd_budget)

    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
