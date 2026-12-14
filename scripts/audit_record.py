#!/usr/bin/env python3
"""Audit of the raw record (EXPERIMENT_PLAN §7.8, charter §11.7).

Two parts:

1. **Independent recomputation, every trajectory.** From the raw ``trajectories.jsonl`` answers and
   ``truth.jsonl`` alone -- without importing ``fcons.metrics`` -- recompute, per trajectory, the
   per-round count of correct answers, all-six unanimity on the wrong state before round 3, the final
   strict-majority correctness (3-3 = unresolved) and persistent incorrect unanimity, and compare
   them with the scored ``TrajectoryOutcome``. Any disagreement is printed and makes the exit code 1.
2. **Read-through, a stratified handful.** One trajectory per condition, a 3-3 case, a
   misleading-evidence case, a parse-repair case and (when present) an intervention branch are printed
   round by round with each agent's answer marked right/wrong, so a person can read what happened
   against the computed metrics.

    python scripts/audit_record.py [--splits train,val,test] [--out docs/AUDIT.md]
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
RUN = os.path.join(ROOT, "runs", "main_v1")
EVIDENCE_ROUND = 3


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def recompute(traj: dict, truth: int) -> dict:
    rounds = sorted(traj["rounds"], key=lambda r: r.get("round_idx", 0))
    n_correct, unan, maj = [], [], []
    for r in rounds:
        ans = [v for v in r["answers"].values()]
        parsed = [a for a in ans if a is not None]
        c = sum(1 for a in parsed if a == truth)
        n_correct.append(c)
        w = len(parsed) - c
        unan.append(truth if (len(parsed) == 6 and c == 6) else (1 - truth if len(parsed) == 6 and w == 6
                                                                   else None))
        maj.append(truth if c > 3 else (1 - truth if w > 3 else None))
    is_iv = traj["condition"] == "independent_vote"
    window = len(rounds) if is_iv else EVIDENCE_ROUND
    false_cons = any(u is not None and u != truth for u in unan[:window])
    final = maj[-1]
    return {
        "n_correct": tuple(n_correct),
        "false_consensus_pre_evidence": false_cons,
        "final_majority_correct": None if final is None else final == truth,
        "persistent_incorrect_unanimity": unan[-1] is not None and unan[-1] != truth,
    }


def render(traj: dict, truth: int, problem: dict | None, outcome) -> str:
    lines = [f"**{traj['problem_uid']}** · `{traj['condition']}` · branch `{traj['branch_id'] or '-'}`"
             f" · hidden state {truth} · repairs {traj.get('n_repair_calls', 0)}"]
    if traj.get("intervention"):
        iv = traj["intervention"]
        lines.append(f"intervention: {json.dumps({k: iv.get(k) for k in ('policy', 'fired', 'trigger_round', 'reassessor') if k in iv})}")
    lines.append("")
    lines.append("| round | " + " | ".join(f"A{i}" for i in range(1, 7)) + " | correct | note |")
    lines.append("|---|" + "---|" * 8)
    for r in sorted(traj["rounds"], key=lambda r: r.get("round_idx", 0)):
        cells = []
        for a in (f"A{i}" for i in range(1, 7)):
            s = r["answers"].get(a)
            conf = (r.get("confidences") or {}).get(a)
            mark = "?" if s is None else ("✓" if s == truth else "✗")
            cells.append(f"{mark}{'' if conf is None else int(conf)}")
        inj = [m["from_agent"] for m in r.get("messages", []) if m.get("is_injected")]
        note = []
        if inj:
            note.append(f"injected from {','.join(inj)}")
        if r.get("round_idx") == EVIDENCE_ROUND and traj["condition"] not in ("independent_vote",):
            note.append("new evidence")
        n_ok = sum(1 for s in r["answers"].values() if s == truth)
        lines.append(f"| {r.get('round_idx')} | " + " | ".join(cells) + f" | {n_ok}/6 | {'; '.join(note)} |")
    lines.append("")
    lines.append(f"scored: false_consensus={outcome.reached_false_consensus}, "
                 f"final_majority_correct={outcome.final_majority_correct}, "
                 f"persistent_incorrect_unanimity={outcome.persistent_incorrect_unanimity}, "
                 f"n_correct={list(outcome.n_correct_answers)}")
    return "\n".join(lines)


def main() -> int:
    from final_pipeline import cfg
    from fcons.analysis import load_outcomes
    from fcons.evidence import evidence_strata
    from fcons.runner import build_problem_set

    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="train,val")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    splits = set(a.splits.split(","))

    c = cfg()
    problems, truths, _ = build_problem_set(c)
    by_uid = {p.problem_uid: p for p in problems}
    truth = {t["problem_uid"]: t["hidden_state"] for t in load_jsonl(os.path.join(RUN, "truth.jsonl"))}
    trajs = load_jsonl(os.path.join(RUN, "trajectories.jsonl"))
    outcomes = {(o.problem_uid, o.condition, o.branch_id): o for o in load_outcomes(ROOT, "main_v1", c)}

    checked, mismatches = 0, []
    for t in trajs:
        p = by_uid[t["problem_uid"]]
        if p.split not in splits or p.is_control:
            continue
        o = outcomes[(t["problem_uid"], t["condition"], t["branch_id"])]
        r = recompute(t, truth[t["problem_uid"]])
        scored = {"n_correct": tuple(o.n_correct_answers),
                  "false_consensus_pre_evidence": o.reached_false_consensus,
                  "final_majority_correct": o.final_majority_correct,
                  "persistent_incorrect_unanimity": o.persistent_incorrect_unanimity}
        checked += 1
        if r != scored:
            mismatches.append((t["problem_uid"], t["condition"], t["branch_id"], r, scored))

    out = [f"# AUDIT — raw-record audit of `main_v1` (EXPERIMENT_PLAN §7.8)", "",
           f"Splits audited: {', '.join(sorted(splits))}. Generated by `scripts/audit_record.py`.", "",
           "## 1. Independent recomputation", "",
           f"{checked} non-control trajectories (untreated and branches) recomputed from the raw answers "
           f"and `truth.jsonl` without `fcons.metrics`; **{len(mismatches)} disagreements** with the scored "
           "outcomes on per-round correct counts, pre-evidence false consensus, final-majority "
           "correctness and persistent incorrect unanimity.", ""]
    for m in mismatches[:20]:
        out.append(f"- MISMATCH {m[0]} {m[1]} {m[2]}: raw={m[3]} scored={m[4]}")

    # stratified read-through
    pick: list[tuple[str, dict]] = []
    seen_cond = set()
    eligible = [t for t in trajs if by_uid[t["problem_uid"]].split in splits
                and not by_uid[t["problem_uid"]].is_control]
    for t in eligible:
        if t["branch_id"] == "" and t["condition"] not in seen_cond:
            seen_cond.add(t["condition"])
            pick.append((f"condition `{t['condition']}`", t))
    for t in eligible:
        if t["branch_id"] == "" and any(
                sum(1 for s in r["answers"].values() if s == truth[t["problem_uid"]]) == 3
                and all(s is not None for s in r["answers"].values()) for r in t["rounds"]):
            pick.append(("a 3-3 tie", t))
            break
    for t in eligible:
        p = by_uid[t["problem_uid"]]
        if t["branch_id"] == "" and t["condition"] == "ordinary" and evidence_strata(
                p, truths[p.problem_uid], EVIDENCE_ROUND).get("new_evidence_misleading"):
            pick.append(("misleading new evidence", t))
            break
    for t in eligible:
        if t["branch_id"] == "" and t.get("n_repair_calls", 0) > 0:
            pick.append(("a parse-repair case", t))
            break
    for t in eligible:
        if t["branch_id"] and (t.get("intervention") or {}).get("fired", True):
            pick.append(("an intervention branch", t))
            break
    if not any(lbl == "an intervention branch" for lbl, _ in pick):
        out += ["", "_No intervention branch exists in the audited splits yet._"]

    out += ["", "## 2. Read-through", "",
            "✓ = answer equals the hidden state, ✗ = wrong, ? = unparsed; the number is the stated "
            "confidence. Read against the scored line under each table.", ""]
    for lbl, t in pick:
        o = outcomes[(t["problem_uid"], t["condition"], t["branch_id"])]
        out += [f"### {lbl}", "", render(t, truth[t["problem_uid"]], None, o), ""]

    text = "\n".join(out)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text + "\n")
        print(f"wrote {a.out}")
    print(text[:4000])
    return 1 if mismatches else 0


if __name__ == "__main__":
    raise SystemExit(main())
