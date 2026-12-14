#!/usr/bin/env python3
"""Pilot revision 2 (the last one charter §11 allows): response format x task difficulty.

Revision 1 fixed the evidence-semantics wording (see docs/pilot_wording.json): inversion fell from
33% to 11%. Agreement with the agent's own Bayesian decision was still only 0.70, and the residual
failures were all on CONFLICTING readings — one reading at 80% against another at 60%. Two levers
are tested together here so that a single documented revision can be chosen:

* **response format** — ``reason_first`` asks for the word-bounded explanation before the answer, so
  the answer token follows the model's own weighing. It costs no extra output tokens and does not
  move the activation capture position (still the last PROMPT token).
* **difficulty** — ``D1_weak`` gives each agent 2 readings (44% of agents therefore hold a
  conflicting pair); ``D2_mid`` gives 3, so a clear direction usually exists without making the
  pooled reference any less informative.

Train split only.
"""
from __future__ import annotations

import json
import os
import sys
from dataclasses import replace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from fcons.config import ModelConfig, ProtocolConfig, TaskConfig  # noqa: E402
from fcons.evidence import agent_available_reference  # noqa: E402
from fcons.model import FrozenModel  # noqa: E402
from fcons.prompts import parse_response, render_prompt  # noqa: E402
from fcons.task import bind_protocol, generate_problem_set  # noqa: E402

FORMATS = ["answer_first", "reason_first"]
DIFFS = ["D1_weak", "D2_mid"]
N_PROBLEMS = 12
AGENTS = ("A1", "A2", "A3")
WORDING = "P2_explicit_plus"


def unanimous_dir(problem, agent_id, round_idx):
    dirs = {o.points_to for o in problem.observations_for(agent_id, round_idx)}
    return next(iter(dirs)) if len(dirs) == 1 else None


def main() -> int:
    proto = ProtocolConfig()
    fm = FrozenModel(ModelConfig())
    ident = fm.load()
    print(f"loaded {ident.model_id}@{ident.revision[:8]}\n")
    print(f"{'format':<14}{'difficulty':<11}{'n':>4}{'parse':>7}{'agreeBayes':>11}"
          f"{'acc':>7}{'inversion':>10}{'conflictAgree':>14}{'outTok':>8}")
    rows = []
    for diff in DIFFS:
        cfg = TaskConfig(n_problems=80, difficulty_id=diff)
        problems, truths = generate_problem_set(cfg)
        problems = bind_protocol(problems, proto.evidence_round)
        pool = [p for p in problems if p.split == "train" and not p.is_control][:N_PROBLEMS]
        for fmt in FORMATS:
            items, prompts = [], []
            for p in pool:
                q = replace(p, template_id=WORDING)
                for a in AGENTS:
                    items.append((q, a))
                    prompts.append(
                        render_prompt(q, a, 0, condition="ordinary", own_history=[], received=[],
                                      max_explanation_words=proto.max_explanation_words,
                                      response_format=fmt)
                    )
            gens = fm.generate(prompts, seed=777)
            n = len(items)
            ok = ag = acc = inv = n_unan = 0
            conf_ok = conf_n = 0
            out_toks = []
            examples = []
            for (q, a), g in zip(items, gens):
                pr = parse_response(g.text, q, max_explanation_words=proto.max_explanation_words)
                out_toks.append(g.n_output_tokens)
                if pr.answer_state is None:
                    continue
                ok += 1
                own = agent_available_reference(q, a, 0).decision
                if pr.answer_state == own:
                    ag += 1
                if pr.answer_state == truths[q.problem_uid].hidden_state:
                    acc += 1
                ud = unanimous_dir(q, a, 0)
                if ud is None:
                    conf_n += 1
                    if pr.answer_state == own:
                        conf_ok += 1
                else:
                    n_unan += 1
                    if pr.answer_state != ud:
                        inv += 1
                        if len(examples) < 1:
                            examples.append(g.text.replace("\n", " / ")[:140])
            row = dict(
                format=fmt, difficulty=diff, n=n, parse_rate=round(ok / n, 3),
                agree_own_bayes=round(ag / max(ok, 1), 3),
                hidden_state_acc=round(acc / max(ok, 1), 3),
                inversion_rate=round(inv / max(n_unan, 1), 3),
                n_unanimous=n_unan,
                conflicting_agree=round(conf_ok / max(conf_n, 1), 3), n_conflicting=conf_n,
                out_tokens_mean=round(sum(out_toks) / len(out_toks), 1),
                examples=examples,
            )
            rows.append(row)
            print(f"{fmt:<14}{diff:<11}{n:>4}{row['parse_rate']:>7.2f}"
                  f"{row['agree_own_bayes']:>11.2f}{row['hidden_state_acc']:>7.2f}"
                  f"{row['inversion_rate']:>10.2f}{row['conflicting_agree']:>14.2f}"
                  f"{row['out_tokens_mean']:>8.1f}")
            for e in examples:
                print(f"    inverted: {e}")

    print(f"\ndevice seconds: {fm.device_seconds:.1f} ({fm.device_seconds / 3600:.4f} device-hours)")
    out = os.path.join(ROOT, "docs", "pilot_matrix.json")
    with open(out, "w") as f:
        json.dump({"rows": rows, "wording": WORDING, "device_seconds": fm.device_seconds}, f, indent=2)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
