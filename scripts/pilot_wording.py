#!/usr/bin/env python3
"""Pilot revision 1: choose the evidence-semantics wording the model actually understands.

Charter §11 permits at most two documented revisions to the task or protocol during the pilot, and
§7 requires a difficulty "that the model understands". The first model check found a systematic
MISREADING rather than a difficulty problem: with the terse "accuracy 60%" phrasing the model
answered the label its own readings opposed, writing e.g. "both probes reported TYPE-M, but their
lower accuracies suggest TYPE-K".

The decisive metric here is the **inversion rate**: the fraction of decisions where every one of the
agent's own readings points to one label and the model answers the other. That is unambiguous
misunderstanding, independent of any difficulty judgement. Secondary: agreement with the agent's own
Bayesian decision, parse rate, and hidden-state accuracy.

Train-split problems only. No test data is touched.
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter
from dataclasses import replace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from fcons.config import ModelConfig, ProtocolConfig, TaskConfig  # noqa: E402
from fcons.evidence import agent_available_reference  # noqa: E402
from fcons.model import FrozenModel  # noqa: E402
from fcons.prompts import parse_response, render_prompt  # noqa: E402
from fcons.task import bind_protocol, generate_problem_set  # noqa: E402

VARIANTS = ["P0_accuracy", "P1_explicit", "P2_explicit_plus"]
N_PROBLEMS = 10
AGENTS = ("A1", "A2")


def unanimous_own_direction(problem, agent_id, round_idx):
    """The label all of this agent's own readings point to, or None if they disagree."""
    obs = problem.observations_for(agent_id, round_idx)
    dirs = {o.points_to for o in obs}
    return next(iter(dirs)) if len(dirs) == 1 else None


def main() -> int:
    proto = ProtocolConfig()
    cfg = TaskConfig(n_problems=60)
    problems, truths = generate_problem_set(cfg)
    problems = bind_protocol(problems, proto.evidence_round)
    train = [p for p in problems if p.split == "train"]
    main_p = [p for p in train if not p.is_control][:N_PROBLEMS]
    ctrl_p = [p for p in train if p.is_control][:N_PROBLEMS]

    fm = FrozenModel(ModelConfig())
    ident = fm.load()
    print(f"loaded {ident.model_id}@{ident.revision[:8]}\n")

    rows = []
    for variant in VARIANTS:
        for kind, pool in (("main", main_p), ("control", ctrl_p)):
            items, prompts = [], []
            for p in pool:
                q = replace(p, template_id=variant)
                for a in AGENTS:
                    items.append((q, a))
                    prompts.append(
                        render_prompt(q, a, 0, condition="ordinary", own_history=[], received=[],
                                      max_explanation_words=proto.max_explanation_words)
                    )
            gens = fm.generate(prompts, seed=4242)
            n = len(items)
            parsed_ok = agree_bayes = correct = inverted = n_unan = 0
            examples = []
            for (q, a), g in zip(items, gens):
                pr = parse_response(g.text, q, max_explanation_words=proto.max_explanation_words)
                if pr.answer_state is None:
                    continue
                parsed_ok += 1
                own = agent_available_reference(q, a, 0).decision
                if pr.answer_state == own:
                    agree_bayes += 1
                if pr.answer_state == truths[q.problem_uid].hidden_state:
                    correct += 1
                ud = unanimous_own_direction(q, a, 0)
                if ud is not None:
                    n_unan += 1
                    if pr.answer_state != ud:
                        inverted += 1
                        if len(examples) < 2:
                            examples.append(g.text.replace("\n", " / ")[:150])
            rows.append(
                dict(
                    variant=variant, kind=kind, n=n, parsed=parsed_ok,
                    parse_rate=round(parsed_ok / n, 3),
                    agree_own_bayes=round(agree_bayes / max(parsed_ok, 1), 3),
                    hidden_state_acc=round(correct / max(parsed_ok, 1), 3),
                    n_unanimous_own=n_unan,
                    inversion_rate=round(inverted / max(n_unan, 1), 3),
                    inverted=inverted, examples=examples,
                )
            )
            r = rows[-1]
            print(f"{variant:<18} {kind:<8} n={n:<3} parse={r['parse_rate']:.2f} "
                  f"agree_own_bayes={r['agree_own_bayes']:.2f} acc={r['hidden_state_acc']:.2f} "
                  f"INVERSION={r['inversion_rate']:.2f} ({inverted}/{n_unan})")
            for e in examples:
                print(f"       inverted example: {e}")

    print(f"\ntotal device seconds: {fm.device_seconds:.1f} "
          f"({fm.device_seconds / 3600:.4f} device-hours)")
    out = os.path.join(ROOT, "docs", "pilot_wording.json")
    with open(out, "w") as f:
        json.dump({"rows": rows, "device_seconds": fm.device_seconds,
                   "model": ident.as_dict()}, f, indent=2)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
