"""Figures, generated from saved results only.

Charter §12: a results figure exists **only if its experiment actually ran**. Every function here
returns ``None`` and says why when its inputs are absent, rather than drawing an empty or invented
panel. Method illustrations are drawn as clearly labelled schematics and named as such.

Design rules followed, and why they are not taste:

* **One axis per panel, never two y-scales.** Where two measures of different scale must be compared
  (intervention benefit against its cost) they get two panels, not one dual-axis plot.
* **Categorical colour is assigned by entity in a fixed order and never cycled**, so a figure that
  drops a condition does not repaint the survivors.
* The palette is the validated reference instance. Three of its five slots fall below 3:1 against the
  chart surface, which obliges *relief*: every series also carries a direct label and its own marker,
  and the underlying numbers are in the results JSON.
* Uncertainty and sample counts are drawn, not implied. Every rate shows its interval and its k/n,
  and an outcome with an empty risk set is drawn as "undefined", never as zero — those are different
  claims.
"""
from __future__ import annotations

import json
import os
from typing import Sequence

#: Validated categorical palette (light surface #fcfcfb), assigned by entity in fixed order.
#: Checked with the dataviz validator:
#:   "#2a78d6,#eb6834,#1baf7a,#eda100,#e87ba4" --mode light
#:   lightness band PASS · chroma floor PASS · CVD separation PASS (worst adjacent dE 9.1 protan)
#:   normal-vision floor PASS (worst 19.6) · contrast WARN -> relief required, hence the direct
#:   labels and per-series markers below.
SERIES_COLORS: dict[str, str] = {
    "ordinary": "#2a78d6",
    "inject_wrong": "#eb6834",
    "inject_right": "#1baf7a",
    "independent_vote": "#eda100",
    "independent_update": "#e87ba4",
}
SERIES_MARKERS: dict[str, str] = {
    "ordinary": "o",
    "inject_wrong": "s",
    "inject_right": "^",
    "independent_vote": "D",
    "independent_update": "v",
}
CONDITION_ORDER: tuple[str, ...] = (
    "ordinary", "inject_wrong", "inject_right", "independent_vote", "independent_update",
)

SURFACE = "#fcfcfb"
INK = "#1a1a19"
INK_SECONDARY = "#5c5b55"
GRID = "#e3e2dd"
EVIDENCE_RED = "#d03b3b"


def _style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": GRID,
        "xtick.color": INK_SECONDARY,
        "ytick.color": INK_SECONDARY,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 9,
        "axes.titlesize": 10,
        "legend.frameon": False,
        "lines.linewidth": 2.0,
        "lines.markersize": 5,
    })
    return plt


def _load(path: str) -> dict | None:
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _finite(x) -> bool:
    return x is not None and x == x


# ------------------------------------------------------------------- fig 1: protocol schematic
def fig_protocol(out_path: str, *, n_agents: int = 6, n_rounds: int = 6, evidence_round: int = 3,
                 injection_round: int = 1) -> str:
    """Figure 1 - task and communication protocol. A SCHEMATIC, not a result.

    Every element gets its own horizontal band in data coordinates - phase labels above the grid,
    round labels below it, and a two-line key below those - so no two pieces of text can overlap
    whatever the round or agent count. The two annotations are a key rather than arrows pointing
    into the grid, which is what kept colliding with the round labels.
    """
    plt = _style()
    Y_ROUNDS = -0.85
    Y_KEY_1 = -1.85
    Y_KEY_2 = -2.75
    fig, ax = plt.subplots(figsize=(7.8, 3.9))
    ax.set_xlim(-1.2, n_rounds - 0.45)
    ax.set_ylim(-3.2, n_agents + 0.75)
    ax.axis("off")

    # a Rectangle rather than axvspan, so the pre-evidence band covers the GRID only and does not
    # run down behind the key
    from matplotlib.patches import Rectangle

    ax.add_patch(Rectangle((-0.45, Y_ROUNDS - 0.35), (evidence_round - 0.5) - (-0.45),
                           (n_agents - 0.35) - (Y_ROUNDS - 0.35),
                           facecolor="#f1f0ec", edgecolor="none", zorder=0))
    ax.text((evidence_round - 0.95) / 2, n_agents - 0.2, "1 independent decision\n+ 2 peer rounds",
            ha="center", va="bottom", color=INK_SECONDARY, fontsize=8)
    ax.text((evidence_round - 0.5 + n_rounds - 1) / 2, n_agents - 0.2,
            "new evidence,\nthen 3 further peer rounds", ha="center", va="bottom",
            color=INK_SECONDARY, fontsize=8)

    # row 0 is the bottom row and is agent A6, whose outgoing message is the one replaced
    for row in range(n_agents):
        ax.text(-0.72, row, f"A{n_agents - row}", va="center", ha="right", fontsize=8,
                color=INK_SECONDARY)
        for r in range(n_rounds):
            injected = (r == injection_round and row == 0)
            ax.scatter([r], [row], s=82, marker="s",
                       color=SERIES_COLORS["inject_wrong"] if injected
                       else SERIES_COLORS["ordinary"],
                       edgecolors=SURFACE, linewidths=1.3, zorder=3)
    for r in range(n_rounds):
        ax.text(r, Y_ROUNDS, f"r{r}", ha="center", va="center", fontsize=8, color=INK_SECONDARY)

    ax.plot([evidence_round - 0.5] * 2, [-0.45, n_agents - 0.35], color=EVIDENCE_RED, lw=1.6,
            ls=(0, (4, 2)), zorder=2)

    # --- key, one entry per non-default element
    ax.scatter([-0.45], [Y_KEY_1], s=82, marker="s", color=SERIES_COLORS["inject_wrong"],
               edgecolors=SURFACE, linewidths=1.3, clip_on=False)
    ax.text(-0.22, Y_KEY_1, "at r1 one outgoing message is replaced by a scripted peer: "
                            "confidently\nincorrect, or matched correct. That agent then resumes "
                            "ordinary behaviour.",
            fontsize=8, color=INK, va="center", ha="left")
    ax.plot([-0.5, -0.4], [Y_KEY_2 - 0.16, Y_KEY_2 + 0.16], color=EVIDENCE_RED, lw=1.6,
            ls=(0, (2, 1.4)), clip_on=False)
    ax.text(-0.22, Y_KEY_2, "3 new readings are broadcast to every agent before r3.",
            fontsize=8, color=INK, va="center", ha="left")

    ax.set_title("Six agents, separate contexts, one frozen model\n"
                 "fully connected, simultaneous rounds", loc="left", color=INK, pad=8)
    fig.text(0.012, 0.012,
             "Schematic, not a result. Each square is one agent's decision in one round; every "
             "agent reads only\ncompleted prior rounds, so execution order confers no information.",
             fontsize=7.5, color=INK_SECONDARY, va="bottom")
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


# ------------------------------------------------- fig 2: accuracy and agreement across rounds
def fig_rounds(results_json: str, out_path: str) -> str | None:
    """Figure 2 — group accuracy and agreement by round, per condition."""
    d = _load(results_json)
    if not d or not d.get("accuracy_by_round"):
        return None
    plt = _style()
    rows = d["accuracy_by_round"]
    conds = [c for c in CONDITION_ORDER if any(r["condition"] == c for r in rows)]
    ev = next((r["round"] for r in rows if r.get("post_evidence")), None)
    max_round = max(r["round"] for r in rows)
    # per-condition n, because arms can be at different completion states and a curve drawn from
    # 4 trajectories must not look like one drawn from 150
    n_by_cond = {c: max(r["n_trajectories"] for r in rows if r["condition"] == c) for c in conds}

    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.5), sharex=True)
    panels = [
        ("frac_majority_correct", "Group majority correct", (0, 1.04)),
        ("frac_unanimous", "All six agree", (0, 1.04)),
        ("mean_entropy_bits", "Answer entropy (bits)", None),
    ]
    for ax, (key, title, ylim) in zip(axes, panels):
        if ev is not None:
            ax.axvline(ev - 0.5, color=EVIDENCE_RED, lw=1.2, ls=(0, (4, 2)), zorder=1)
        ends: list[tuple[float, str]] = []
        for c in conds:
            sel = sorted([r for r in rows if r["condition"] == c], key=lambda r: r["round"])
            xs = [r["round"] for r in sel]
            ys = [r[key] for r in sel]
            ax.plot(xs, ys, color=SERIES_COLORS[c], marker=SERIES_MARKERS[c],
                    markeredgecolor=SURFACE, markeredgewidth=1.0,
                    label=f"{c}  (n={n_by_cond[c]})", zorder=3)
            ends.append((ys[-1], c))
        ax.set_title(title, loc="left")
        ax.set_xlabel("round")
        ax.set_xticks(list(range(max_round + 1)))
        ax.set_xlim(-0.25, max_round + 2.1)
        ax.grid(axis="y", zorder=0)
        if ylim:
            ax.set_ylim(*ylim)
        # direct labels, greedily pushed apart so two arms ending at similar values stay legible
        lo, hi = ax.get_ylim()
        min_gap = 0.055 * (hi - lo)
        placed: list[float] = []
        for yv, c in sorted(ends, reverse=True):
            ty = yv
            for q in placed:
                if abs(ty - q) < min_gap:
                    ty = q - min_gap
            placed.append(ty)
            ax.annotate(c, xy=(max_round, yv), xytext=(max_round + 0.22, ty),
                        fontsize=7, color=INK_SECONDARY, va="center", ha="left",
                        annotation_clip=False)
    if ev is not None:
        axes[0].text(ev - 0.42, 0.05, "new evidence", fontsize=7.5, color=EVIDENCE_RED)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(conds), fontsize=8,
               bbox_to_anchor=(0.5, -0.03))
    fig.suptitle(f"Accuracy and agreement across rounds  "
                 f"(n = {d['n_problems']} problems, {d['n_trajectories']} trajectories)",
                 x=0.012, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0.09, 1, 0.93))
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


# --------------------------------------------------------- fig 3: outcome rates with intervals
def fig_rates(results_json: str, out_path: str, *, outcomes: Sequence[str] | None = None) -> str | None:
    """Figure 3 — pre-registered outcome rates by condition, with intervals and k/n."""
    d = _load(results_json)
    if not d or not d.get("rates_by_condition"):
        return None
    plt = _style()
    outcomes = list(outcomes or [
        "false_consensus_pre_evidence", "persistent_incorrect_unanimity",
        "final_majority_correct", "final_majority_agrees_pooled_bayes",
        "recovered_given_false_consensus",
    ])
    rows = [r for r in d["rates_by_condition"] if r["outcome"] in outcomes]
    conds = [c for c in CONDITION_ORDER if any(r["condition"] == c for r in rows)]

    fig, axes = plt.subplots(1, len(outcomes),
                             figsize=(2.5 * len(outcomes), 0.40 * len(conds) + 1.55), sharey=True)
    if len(outcomes) == 1:
        axes = [axes]
    for ax, outcome in zip(axes, outcomes):
        ys = list(range(len(conds)))[::-1]
        for y, c in zip(ys, conds):
            r = next((x for x in rows if x["condition"] == c and x["outcome"] == outcome), None)
            if r is None or not _finite(r.get("point")):
                ax.text(0.03, y, "undefined\n(0 applicable trials)", fontsize=6.8,
                        color=INK_SECONDARY, va="center")
                continue
            lo, hi = r["ci_low"], r["ci_high"]
            ax.plot([lo, hi], [y, y], color=SERIES_COLORS[c], lw=2.0, solid_capstyle="round",
                    zorder=2)
            ax.scatter([r["point"]], [y], s=44, color=SERIES_COLORS[c], marker=SERIES_MARKERS[c],
                       edgecolors=SURFACE, linewidths=1.0, zorder=3)
            ax.text(min(hi + 0.04, 1.02), y,
                    f"{r['point']:.2f}  ({r['n_successes']}/{r['n_trials']})",
                    fontsize=6.8, color=INK_SECONDARY, va="center")
        ax.set_yticks(ys)
        ax.set_yticklabels(conds, fontsize=8)
        # explicit row limits: otherwise two conditions get spread over the whole panel height and
        # the figure reads as if the arms were far apart on some hidden axis
        ax.set_ylim(-0.65, len(conds) - 0.35)
        ax.set_xlim(-0.03, 1.55)
        ax.set_xticks([0, 0.5, 1.0])
        ax.set_title(outcome.replace("_", " "), loc="left", fontsize=8.2)
        ax.grid(axis="x", zorder=0)
    fig.suptitle(f"Pre-registered outcome rates with problem-level bootstrap intervals  "
                 f"(n = {d['n_problems']} problems)", x=0.012, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ------------------------------------------------------ fig 4: probe incremental value (if run)
def fig_probes(probe_json: str, out_path: str) -> str | None:
    """Figure 4 — discrimination by feature set, per probe target. Only if the probes ran."""
    d = _load(probe_json)
    if not d or not d.get("targets"):
        return None
    plt = _style()
    targets = d["targets"]
    fsets = d.get("feature_sets") or []
    # one hue, ordinal by information content: more information = darker
    ramp = ["#9ec5f4", "#5598e7", "#2a78d6", "#1c5cab", "#104281"]
    fig, axes = plt.subplots(1, len(targets), figsize=(3.4 * len(targets), 0.5 * len(fsets) + 2.2),
                             sharey=True)
    if len(targets) == 1:
        axes = [axes]
    for ax, (tname, t) in zip(axes, targets.items()):
        ys = list(range(len(fsets)))[::-1]
        for y, fs in zip(ys, fsets):
            row = (t or {}).get(fs)
            if not row or not _finite(row.get("auc")):
                ax.text(0.515, y, (row or {}).get("reason", "not run"), fontsize=6.8,
                        color=INK_SECONDARY, va="center")
                continue
            ax.barh([y], [row["auc"] - 0.5], left=0.5, height=0.55,
                    color=ramp[min(fsets.index(fs), len(ramp) - 1)], edgecolor=SURFACE,
                    linewidth=1.5, zorder=2)
            lab = f"{row['auc']:.3f}"
            if _finite(row.get("ci_low")):
                lab += f"  [{row['ci_low']:.2f}, {row['ci_high']:.2f}]"
            ax.text(row["auc"] + 0.008, y, lab, fontsize=6.8, color=INK_SECONDARY, va="center")
        if _finite((t or {}).get("shuffled_control_auc")):
            ax.axvline(t["shuffled_control_auc"], color=EVIDENCE_RED, lw=1.2, ls=(0, (3, 2)))
            ax.text(t["shuffled_control_auc"], len(fsets) - 0.35, " shuffled-label control",
                    fontsize=6.8, color=EVIDENCE_RED)
        ax.axvline(0.5, color=INK_SECONDARY, lw=1.0)
        ax.set_yticks(ys)
        ax.set_yticklabels(fsets, fontsize=8)
        ax.set_xlim(0.45, 1.12)
        ax.set_title(tname.replace("_", " "), loc="left", fontsize=8.2)
        ax.set_xlabel("held-out ROC-AUC")
        ax.grid(axis="x", zorder=0)
    fig.suptitle("Do activations add anything beyond the observable record?", x=0.012, ha="left",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------- fig 5: intervention effect and cost (two panels)
def fig_policies(policy_json: str, out_path: str) -> str | None:
    """Figure 5 — policy effect on accuracy beside its realized cost. Two panels, never two y-axes."""
    d = _load(policy_json)
    if not d or not d.get("policies"):
        return None
    plt = _style()
    pols = d["policies"]
    names = list(pols)
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 0.5 * len(names) + 2.2))
    ys = list(range(len(names)))[::-1]
    for y, name in zip(ys, names):
        p = pols[name]
        col = INK_SECONDARY if name == "none" else SERIES_COLORS["ordinary"]
        pt, lo, hi = p.get("delta_accuracy"), p.get("delta_accuracy_ci_low"), p.get("delta_accuracy_ci_high")
        if _finite(pt):
            if _finite(lo) and _finite(hi):
                axes[0].plot([lo, hi], [y, y], color=col, lw=2.0, solid_capstyle="round", zorder=2)
                axes[0].text(hi + 0.005, y, f"{pt:+.3f}", fontsize=6.8, color=INK_SECONDARY,
                             va="center")
            axes[0].scatter([pt], [y], s=44, color=col, edgecolors=SURFACE, linewidths=1.0, zorder=3)
        else:
            axes[0].text(0.005, y, "undefined", fontsize=6.8, color=INK_SECONDARY, va="center")
        calls = p.get("realized_calls_per_trajectory", 0.0) or 0.0
        axes[1].barh([y], [calls], height=0.55, color="#eda100", edgecolor=SURFACE, linewidth=1.5,
                     zorder=2)
        axes[1].text(calls + 0.06, y,
                     f"{calls:.2f} calls · {p.get('device_seconds_per_trajectory', 0) or 0:.1f}s · "
                     f"fired {p.get('realized_rate', 0) or 0:.0%}",
                     fontsize=6.8, color=INK_SECONDARY, va="center")
    axes[0].axvline(0, color=INK_SECONDARY, lw=1.0)
    for ax, title, xlabel in (
        (axes[0], "Effect on final group accuracy", "difference vs no intervention"),
        (axes[1], "Realized cost", "extra model calls per trajectory"),
    ):
        ax.set_yticks(ys)
        ax.set_yticklabels(names, fontsize=8)
        ax.set_title(title, loc="left", fontsize=8.2)
        ax.set_xlabel(xlabel)
        ax.grid(axis="x", zorder=0)
    fig.suptitle(f"Intervention policies: effect beside cost  "
                 f"(n = {d.get('n_problems', '?')} held-out problems)", x=0.012, ha="left",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def build_all(root: str, run_id: str) -> dict[str, str | None]:
    """Generate every figure whose experiment actually produced data."""
    from .store import is_mock_run

    res = os.path.join(root, "results", run_id)
    # Mock fixtures must never overwrite a real figure (charter §10: keep fixtures visibly separate),
    # so a mock run's figures go to their own folder.
    fig_dir = os.path.join(root, "figures", "_mock", run_id) if is_mock_run(run_id) \
        else os.path.join(root, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    return {
        "fig1_protocol": fig_protocol(os.path.join(fig_dir, "fig1_protocol.png")),
        "fig2_rounds": fig_rounds(os.path.join(res, "behavioural.json"),
                                  os.path.join(fig_dir, "fig2_rounds.png")),
        "fig3_rates": fig_rates(os.path.join(res, "behavioural.json"),
                                os.path.join(fig_dir, "fig3_rates.png")),
        "fig4_probes": fig_probes(os.path.join(res, "probes.json"),
                                  os.path.join(fig_dir, "fig4_probes.png")),
        "fig5_policies": fig_policies(os.path.join(res, "policies.json"),
                                      os.path.join(fig_dir, "fig5_policies.png")),
    }
