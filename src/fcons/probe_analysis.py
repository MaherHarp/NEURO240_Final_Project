"""Build probe datasets from a run and evaluate the pre-registered comparisons.

Charter §8, as amended by AMD-01. Three targets:

``private_evidence_direction``
    Which latent state this agent's OWN private readings favour at this round. A charter-specified
    target, and the sanity check that the captured vectors carry evidence at all.
``peer_majority_direction``
    Which state the majority of this agent's PEERS answered in the previous round. The other
    charter-specified target, and the one that asks whether the social signal is represented.
``next_round_answer_change``
    Whether this agent changes its answer at the next round. This is AMD-01's declared substitute
    for *subsequent recovery*, which has no positive class because the groups do not reach false
    consensus. It asks the same incremental-value question on a target that exists.

Every row is one (problem, condition, seed, round, agent) decision point whose activation was
captured. **Prediction time is the round-``r`` prompt**: features and labels use only rounds strictly
before ``r``, which is exactly the information in the prompt whose activation was read, so nothing
generated later can enter a feature. ``features.assert_no_future_information`` re-checks the slice.

The split rule is the charter's: rows are grouped by ``problem_uid``, every fold and bootstrap
resamples problems rather than rows, and the **test split is refused** unless the caller passes
``allow_test=True``, which the CLI only does once the pre-registration freeze is recorded.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict
from typing import Sequence

import numpy as np

from .activations import assemble
from .config import ExperimentConfig
from .communication import problem_for_condition
from .evidence import agent_private_reference
from .features import (
    BEHAVIORAL_KEYS,
    EVIDENCE_MESSAGE_KEYS,
    Dataset,
    behavioral_features,
    dict_block,
    evidence_message_features,
)
from .probes import (
    FEATURE_SETS,
    evaluate,
    fit_probe,
    grouped_cv_select_C,
    paired_auc_difference,
)
from .config import COMMUNICATING_CONDITIONS
from .probes import auc_with_ci
from .runner import build_problem_set, runs_dir

#: EXPERIMENT_PLAN §8.5 minimum viable evidence on the evaluation split.
MIN_POSITIVE_ROWS = 40
MIN_POSITIVE_CLUSTERS = 15
from .store import RunStore

#: Probe targets, all defined in the frame the MODEL SEES.
#:
#: The charter names "private evidence direction" and "peer majority direction" as targets. Both are
#: naturally written in latent-state space -- but in this design that makes them **unidentifiable**,
#: and the reason is our own leakage control. Charter section 5 randomizes the mapping from latent
#: state to displayed label per problem, so latent state 1 is TYPE-K in half the problems and TYPE-M
#: in the other half, and the label pair itself alternates between (TYPE-K, TYPE-M) and
#: (CLASS-R, CLASS-V). An activation encodes what the prompt says; nothing in the prompt recovers the
#: mapping. Measured on 150 real problems: a latent-state probe sits at AUC 0.499 while round index
#: and agent identity -- both structural and present in the text -- decode at AUC 1.000 from the same
#: vectors. So the vectors are informative and correctly aligned; the latent-state target simply is
#: not a function of anything the model can see.
#:
#: The fix is to pose the same question in the display frame: does the evidence favour the option
#: shown FIRST? Display order is counterbalanced, so "first" is a consistent, model-visible frame and
#: the target stays balanced. See DECISIONS.md D-016.
TARGETS: tuple[str, ...] = (
    "private_evidence_favours_first_displayed",
    "peer_majority_favours_first_displayed",
    "answer_change",
)

#: ``answer_change`` is the pre-registered AMD-01 substitute target (EXPERIMENT_PLAN H6 and §11.3):
#: does the answer the agent is ABOUT to give at this round differ from the one it gave at the
#: previous round? The activation is captured at the round-r prompt, before the round-r answer token
#: exists, so this predicts the imminent decision rather than one a full round away. An earlier draft
#: used the forward-looking ``next_round_answer_change``; it is kept because it is a legitimate
#: secondary quantity, but H6 is scored on ``answer_change``.
SECONDARY_TARGETS: tuple[str, ...] = ("next_round_answer_change",)

#: Kept so the limitation is reproducible rather than asserted: these are the latent-space targets
#: the charter literally names, and running them is how the unidentifiability above was established.
LATENT_TARGETS: tuple[str, ...] = (
    "private_evidence_direction",
    "peer_majority_direction",
)

#: Which feature sets are compared for each target. The evidence-and-message block is the control
#: that stops an activation gain from being a rediscovery of prompt content, so it is always present.
COMPARISON_SETS: tuple[str, ...] = (
    "activation_only",
    "behavioral",
    "behavioral+evidence",
    "behavioral+activation",
    "behavioral+evidence+activation",
)


def _peer_majority(answers: dict, agent_id: str) -> int | None:
    peers = [v for a, v in answers.items() if a != agent_id and v is not None]
    if not peers:
        return None
    c1 = sum(1 for v in peers if v == 1)
    c0 = len(peers) - c1
    return 1 if c1 > c0 else (0 if c0 > c1 else None)


def build_dataset(
    root: str,
    run_id: str,
    cfg: ExperimentConfig,
    target: str,
    *,
    splits: Sequence[str] = ("train", "val"),
    conditions: Sequence[str] | None = None,
    allow_test: bool = False,
    layer: int | None = None,
) -> Dataset:
    """Assemble one target's dataset from a run's saved responses and activations."""
    known = TARGETS + SECONDARY_TARGETS + LATENT_TARGETS
    if target not in known:
        raise ValueError(f"unknown target {target!r}; have {known}")
    if "test" in splits and not allow_test:
        raise PermissionError(
            "the test split is closed until the pre-registration is frozen; pass allow_test=True "
            "only after runs/manifest.json -> frozen.frozen_at_utc is set (charter §8, §13)"
        )

    problems, truths, _ = build_problem_set(cfg)
    by_uid = {p.problem_uid: p for p in problems}

    store = RunStore.open_read_only(runs_dir(root), run_id)
    try:
        trajs = {
            (t.problem_uid, t.condition, t.sampling_seed, t.branch_id): t
            for t in store.iter_trajectories()
        }
        rows: list[dict] = []
        for r in store.iter_responses():
            if r.call_kind != "round" or r.is_injected or r.activation_key is None:
                continue
            p0 = by_uid.get(r.problem_uid)
            if p0 is None or p0.split not in splits:
                continue
            if p0.is_control:
                continue  # CTRL_EASY comprehension controls are excluded from every §3 analysis
            if conditions and r.condition not in conditions:
                continue
            if (target in ("peer_majority_direction", "peer_majority_favours_first_displayed")
                    and r.condition not in COMMUNICATING_CONDITIONS):
                continue  # §8.1: T2 is defined only where peer messages are actually shown
            key = (r.problem_uid, r.condition, r.sampling_seed, r.branch_id)
            if key not in trajs:
                continue  # trajectory not finished; its later rounds do not exist yet
            rows.append({"resp": r, "traj": trajs[key], "problem": p0})
    finally:
        store.close()

    if not rows:
        raise ValueError(
            f"no usable rows for target {target!r} in run {run_id!r} over splits {list(splits)}"
        )

    beh: list[dict] = []
    evm: list[dict] = []
    ys: list[int] = []
    groups: list[str] = []
    split_of: list[str] = []
    act_keys: list[str] = []
    index: list[dict] = []
    n_excluded = {"tie_or_undefined": 0, "no_next_round": 0, "no_previous_round": 0}

    for row in rows:
        r = row["resp"]
        traj = row["traj"]
        pb = problem_for_condition(row["problem"], r.condition, cfg.protocol)
        rounds = list(traj.rounds)
        before = [x for x in rounds if int(x["round_idx"]) < r.round_idx]

        # ---- label, defined from information available at the prediction time.
        #      ``first_state`` is the latent state whose label is displayed FIRST in this problem's
        #      prompt; converting a latent direction through it puts the target in the model's frame.
        first_state = pb.display_order[0]
        y: int | None
        if target in ("private_evidence_direction", "private_evidence_favours_first_displayed"):
            d = agent_private_reference(pb, r.agent_id, max(r.round_idx - 1, 0)).decision
            y = d if target == "private_evidence_direction" else (
                None if d is None else int(d == first_state)
            )
        elif target in ("peer_majority_direction", "peer_majority_favours_first_displayed"):
            if not before:
                n_excluded["tie_or_undefined"] += 1
                continue
            last = max(before, key=lambda x: int(x["round_idx"]))
            d = _peer_majority(dict(last["answers"]), r.agent_id)
            y = d if target == "peer_majority_direction" else (
                None if d is None else int(d == first_state)
            )
        elif target == "answer_change":
            # the answer about to be produced at THIS round, against the previous round's answer.
            # r.answer_state is the round-r answer, which post-dates the captured activation, so it
            # is a label and never a feature; `before` is what the features may use.
            if not before or r.answer_state is None:
                n_excluded["no_previous_round"] += 1
                continue
            prev = max(before, key=lambda x: int(x["round_idx"]))
            was = dict(prev["answers"]).get(r.agent_id)
            y = None if was is None else int(was != r.answer_state)
        else:  # next_round_answer_change (secondary)
            nxt = [x for x in rounds if int(x["round_idx"]) == r.round_idx + 1]
            if not nxt or r.answer_state is None:
                n_excluded["no_next_round"] += 1
                continue
            after = dict(nxt[0]["answers"]).get(r.agent_id)
            y = None if after is None else int(after != r.answer_state)
        if y is None:
            n_excluded["tie_or_undefined"] += 1
            continue

        beh.append(behavioral_features(before, r.round_idx,
                                       evidence_round=cfg.protocol.evidence_round,
                                       agent_id=r.agent_id))
        evm.append(evidence_message_features(pb, r.agent_id, r.round_idx, before,
                                             evidence_round=cfg.protocol.evidence_round))
        ys.append(int(y))
        groups.append(r.problem_uid)
        split_of.append(row["problem"].split)
        act_keys.append(r.activation_key)
        index.append({
            "problem_uid": r.problem_uid, "condition": r.condition,
            "sampling_seed": r.sampling_seed, "branch_id": r.branch_id,
            "round_idx": r.round_idx, "agent_id": r.agent_id,
            "response_uid": r.response_uid, "template_id": row["problem"].template_id,
            "is_control": row["problem"].is_control,
        })

    store = RunStore.open_read_only(runs_dir(root), run_id)
    try:
        fm = assemble(store, act_keys)
    finally:
        store.close()

    X_act = fm.layer_slice(layer) if layer is not None else fm.X
    ds = Dataset(
        blocks={
            "behavioral": dict_block(beh, BEHAVIORAL_KEYS),
            "evidence_message": dict_block(evm, EVIDENCE_MESSAGE_KEYS),
            "activation": X_act,
        },
        block_names={
            "behavioral": list(BEHAVIORAL_KEYS),
            "evidence_message": list(EVIDENCE_MESSAGE_KEYS),
            "activation": [f"L{l}_{i}" for l in ((layer,) if layer else fm.layers)
                           for i in range(fm.hidden_size)],
        },
        y=np.asarray(ys, dtype=int),
        groups=np.asarray(groups, dtype=object),
        splits=np.asarray(split_of, dtype=object),
        index=index,
        activation_keys=act_keys,
        meta={"target": target, "layer": layer, "layers_available": list(fm.layers),
              "hidden_size": fm.hidden_size, "n_excluded": n_excluded,
              "run_id": run_id, "splits": list(splits)},
    )
    return ds


def run_target(
    root: str,
    run_id: str,
    cfg: ExperimentConfig,
    target: str,
    *,
    splits: Sequence[str] = ("train", "val"),
    eval_split: str = "val",
    allow_test: bool = False,
    frozen_layer: int | None = None,
    n_boot: int = 2000,
    seed: int = 0,
    progress=print,
) -> dict:
    """Layer selection, regularisation selection and the incremental-value comparison for one target.

    The order is the pre-registration's (EXPERIMENT_PLAN §6.3, §8.3, §11):

    * every probe is fitted on **training rows of the main wording template only**; ``C`` is chosen
      by grouped cross-validation inside those rows;
    * the capture **layer is chosen on the validation split only**. Before the freeze that is done
      here (``eval_split="val"``). After the freeze the frozen layer must be passed in as
      ``frozen_layer``, and evaluating on ``test`` without one raises -- selecting a layer on the
      held-out split is exactly what the freeze forbids;
    * the held-out wording template is evaluated with the frozen main-template probe and **no
      refitting**.
    """
    if eval_split == "test" and frozen_layer is None:
        raise ValueError("evaluating on the test split requires the layer frozen on validation "
                         "(EXPERIMENT_PLAN §8.3, §11.1); pass frozen_layer")
    held_id = cfg.task.held_out_template_id

    def _masks(ds_):
        held = np.asarray([i["template_id"] == held_id for i in ds_.index], dtype=bool)
        return ds_.mask("train") & ~held, ds_.mask(eval_split) & ~held, ds_.mask(eval_split) & held

    full = build_dataset(root, run_id, cfg, target, splits=splits, allow_test=allow_test)
    tr, ev, ev_held = _masks(full)
    out: dict = {
        "target": target,
        "summary": full.summary(),
        "n_excluded": full.meta["n_excluded"],
        "eval_split": eval_split,
        "fit_rows": "train split, main wording template only",
        "layers_available": full.meta["layers_available"],
    }
    pos = full.y[ev] == 1
    out["minimum_viable_evidence"] = {
        "n_positive_rows": int(pos.sum()),
        "n_clusters_with_positive": int(len(set(full.groups[ev][pos].tolist()))),
        "required_positive_rows": MIN_POSITIVE_ROWS,
        "required_clusters": MIN_POSITIVE_CLUSTERS,
    }
    out["minimum_viable_evidence"]["met"] = (
        out["minimum_viable_evidence"]["n_positive_rows"] >= MIN_POSITIVE_ROWS
        and out["minimum_viable_evidence"]["n_clusters_with_positive"] >= MIN_POSITIVE_CLUSTERS
    )
    if tr.sum() < 50 or ev.sum() < 20:
        out["error"] = (f"too few rows to fit: {int(tr.sum())} train / {int(ev.sum())} "
                        f"{eval_split}; reported as a limitation rather than a result")
        return out
    if len(set(full.y[tr].tolist())) < 2 or len(set(full.y[ev].tolist())) < 2:
        out["error"] = ("the target has only one class present; discrimination is undefined and "
                        "this is reported as a limitation (charter §8)")
        return out

    # ---- layer: selected on validation with activations alone (so the choice is about the layer),
    #      or taken from the freeze record when evaluating on test
    if frozen_layer is None:
        layer_scores: dict[str, float] = {}
        best_layer = None
        best = -1.0
        for layer in full.meta["layers_available"]:
            ds_l = build_dataset(root, run_id, cfg, target, splits=splits, allow_test=allow_test,
                                 layer=layer)
            t_l, e_l, _ = _masks(ds_l)
            C, _ = grouped_cv_select_C(ds_l, "activation_only", train_mask=t_l, seed=seed)
            pr = fit_probe(ds_l, "activation_only", train_mask=t_l, C=C, seed=seed)
            auc = evaluate(pr, ds_l, e_l).get("auc", float("nan"))
            layer_scores[str(layer)] = auc
            progress(f"    layer {layer:>2}: {eval_split} AUC {auc:.4f} (C={C})")
            if auc == auc and auc > best:
                best, best_layer = auc, layer
        out["layer_selection"] = {"auc_by_layer": layer_scores, "selected_layer": best_layer,
                                  "selected_on": eval_split}
    else:
        best_layer = frozen_layer
        out["layer_selection"] = {"selected_layer": frozen_layer,
                                  "selected_on": "val (frozen; see docs/FREEZE.md)"}

    ds = build_dataset(root, run_id, cfg, target, splits=splits, allow_test=allow_test,
                       layer=best_layer)
    tr, ev, ev_held = _masks(ds)

    results: dict[str, dict] = {}
    probes: dict[str, object] = {}
    for fs in COMPARISON_SETS:
        C, cvinfo = grouped_cv_select_C(ds, fs, train_mask=tr, seed=seed)
        pr = fit_probe(ds, fs, train_mask=tr, C=C, seed=seed)
        res = evaluate(pr, ds, ev)
        res["C"] = C
        res["cv_mean_auc"] = cvinfo["mean_auc_by_C"][C]
        res["auc_ci"] = auc_with_ci(pr, ds, ev, n_boot=n_boot, seed=seed)  # type: ignore[arg-type]
        results[fs] = res
        probes[fs] = pr
        progress(f"    {fs:<32} {eval_split} AUC {res.get('auc', float('nan')):.4f}  "
                 f"(C={C}, n={res['n_rows']}, pos={res['n_positive']})")

    # ---- shuffled-label controls: what this pipeline reports when the association is destroyed
    out["shuffled_control"] = {}
    for fs in ("activation_only", "behavioral+evidence+activation"):
        Cs, _ = grouped_cv_select_C(ds, fs, train_mask=tr, seed=seed)
        sh = fit_probe(ds, fs, train_mask=tr, C=Cs, shuffle_labels=True, seed=seed)
        out["shuffled_control"][fs] = evaluate(sh, ds, ev).get("auc")
        progress(f"    shuffled-label control {fs:<24} {eval_split} AUC "
                 f"{out['shuffled_control'][fs]:.4f}")
    out["shuffled_control_auc"] = out["shuffled_control"]["behavioral+evidence+activation"]

    # ---- the incremental-value contrasts the charter actually asks for
    contrasts = {}
    for a, b in (("behavioral", "behavioral+activation"),
                 ("behavioral+evidence", "behavioral+evidence+activation"),
                 ("behavioral", "behavioral+evidence")):
        contrasts[f"{b} minus {a}"] = paired_auc_difference(
            probes[a], probes[b], ds, ev, n_boot=n_boot, seed=seed  # type: ignore[arg-type]
        )
    out["contrasts"] = contrasts
    out["by_feature_set"] = results
    out["selected_layer"] = best_layer

    # ---- generalisation to the held-out wording template: frozen probes, no refitting
    if ev_held.sum() >= 20 and len(set(ds.y[ev_held].tolist())) == 2:
        out["held_out_template"] = {"held_out_template_id": held_id}
        for fs in ("activation_only", "behavioral+evidence+activation"):
            out["held_out_template"][fs] = {
                "main_template": evaluate(probes[fs], ds, ev),          # type: ignore[arg-type]
                "held_out_template": evaluate(probes[fs], ds, ev_held),  # type: ignore[arg-type]
            }
    else:
        out["held_out_template"] = {
            "skipped": f"only {int(ev_held.sum())} held-out-template rows on {eval_split}, or one "
                       "class absent"
        }
    return out


def write_probe_results(
    root: str,
    run_id: str,
    cfg: ExperimentConfig,
    *,
    splits: Sequence[str] = ("train", "val"),
    eval_split: str = "val",
    allow_test: bool = False,
    targets: Sequence[str] = TARGETS,
    frozen_layers: dict | None = None,
    n_boot: int = 2000,
    progress=print,
) -> str:
    """Run every target and write results/<run_id>/probes.json in the shape the figure expects."""
    payload: dict = {
        "run_id": run_id,
        "experiment_config_hash": cfg.hash,
        "eval_split": eval_split,
        "feature_sets": list(COMPARISON_SETS),
        "targets": {},
    }
    for t in targets:
        progress(f"  target {t}")
        res = run_target(root, run_id, cfg, t, splits=splits, eval_split=eval_split,
                         allow_test=allow_test, n_boot=n_boot, progress=progress,
                         frozen_layer=(frozen_layers or {}).get(t))
        payload["targets"][t] = {
            **{fs: res.get("by_feature_set", {}).get(fs, {"reason": res.get("error", "not run")})
               for fs in COMPARISON_SETS},
            "shuffled_control_auc": res.get("shuffled_control_auc"),
            "selected_layer": res.get("selected_layer"),
            "layer_selection": res.get("layer_selection"),
            "contrasts": res.get("contrasts"),
            "summary": res.get("summary"),
            "n_excluded": res.get("n_excluded"),
            "held_out_template": res.get("held_out_template"),
            "shuffled_control": res.get("shuffled_control"),
            "minimum_viable_evidence": res.get("minimum_viable_evidence"),
            "error": res.get("error"),
        }
    dest = os.path.join(root, "results", run_id)
    os.makedirs(dest, exist_ok=True)
    path = os.path.join(dest, f"probes_{eval_split}.json" if eval_split != "test" else "probes.json")
    with open(path, "w") as f:
        json.dump(payload, f, indent=2, default=str)
    return path
