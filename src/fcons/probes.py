"""Regularized linear probes on frozen activations, and the incremental-value comparison.

Charter section 8. Three commitments this module encodes, because they are what separates a probe
result from a probing artifact:

1. **Grouped everything.** Every split, every cross-validation fold and every bootstrap resample is
   over *problems*, never over rows. A problem contributes many rows (agents x rounds x conditions)
   and those rows are not independent; splitting by row inflates every number reported here.
2. **Fitted on training data only.** Standardization and dimensionality reduction are fitted inside
   the training fold and applied to validation and test. Layer, regularization strength and any
   threshold are selected on the validation split. The test split is untouched until the design is
   frozen.
3. **The comparison that actually answers the question.** "Do activations help?" is only meaningful
   against what is already observable. Three nested feature sets are compared — behavioural alone,
   behavioural plus the explicit evidence-and-message features written in the prompt, and those plus
   activations — so an activation gain cannot be a rediscovery of prompt content. A shuffled-label
   control bounds what the pipeline reports when there is nothing to find.

Decodability is evidence of representation, not proof that the model causally uses the information
(charter section 8); nothing here licenses a causal claim.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from .activations import TrainOnlyScaler
from .features import Dataset

#: Feature-set names used throughout the analysis and the paper, in increasing information order.
FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "behavioral": ("behavioral",),
    "behavioral+evidence": ("behavioral", "evidence_message"),
    "behavioral+activation": ("behavioral", "activation"),
    "behavioral+evidence+activation": ("behavioral", "evidence_message", "activation"),
    "activation_only": ("activation",),
}

#: Regularization grid searched on the validation split (inverse strength for logistic regression).
C_GRID: tuple[float, ...] = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)

#: Components retained when an activation block is reduced. Chosen so the design matrix stays far
#: smaller than the number of problems in the training split.
DEFAULT_N_COMPONENTS: int = 64


@dataclass
class FittedProbe:
    name: str
    feature_set: str
    blocks: tuple[str, ...]
    C: float
    n_components: int | None
    layer: int | None
    n_train_rows: int
    n_train_problems: int
    coef_norm: float
    scaler: TrainOnlyScaler
    pca_components: np.ndarray | None
    pca_mean: np.ndarray | None
    model: object
    shuffled_control: bool = False
    meta: dict = field(default_factory=dict)

    def transform(self, X: np.ndarray) -> np.ndarray:
        Z = self.scaler.transform(X)
        if self.pca_components is not None:
            Z = (Z - self.pca_mean) @ self.pca_components.T
        return Z

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(self.transform(X))[:, 1]  # type: ignore[union-attr]


def _fit_pca(X: np.ndarray, n_components: int, seed: int = 0):
    """Randomized PCA fitted on training rows only. Returns (components, mean)."""
    from sklearn.decomposition import PCA

    k = int(min(n_components, X.shape[0] - 1, X.shape[1]))
    if k < 1:
        raise ValueError(f"cannot fit PCA: X has shape {X.shape}")
    p = PCA(n_components=k, svd_solver="randomized", random_state=seed)
    p.fit(X)
    return p.components_.astype(np.float64), p.mean_.astype(np.float64)


def fit_probe(
    ds: Dataset,
    feature_set: str,
    *,
    train_mask: np.ndarray,
    C: float,
    n_components: int | None = DEFAULT_N_COMPONENTS,
    shuffle_labels: bool = False,
    seed: int = 0,
    class_weight: str | None = "balanced",
) -> FittedProbe:
    """Fit one probe on the training rows. Nothing outside ``train_mask`` is touched."""
    from sklearn.linear_model import LogisticRegression

    blocks = FEATURE_SETS[feature_set]
    X = ds.X(*blocks)
    y = ds.y.astype(int)
    Xtr, ytr = X[train_mask], y[train_mask]
    if shuffle_labels:
        # Permute labels WITHIN the training rows, keeping the class balance, so the control
        # measures what the pipeline reports when the association is destroyed.
        g = np.random.default_rng(seed)
        ytr = ytr[g.permutation(len(ytr))]

    scaler = TrainOnlyScaler().fit(Xtr)
    Ztr = scaler.transform(Xtr)
    comps = mean = None
    if "activation" in blocks and n_components is not None and Ztr.shape[1] > n_components:
        comps, mean = _fit_pca(Ztr.astype(np.float64), n_components, seed=seed)
        Ztr = (Ztr - mean) @ comps.T

    # L2 is this sklearn's default; naming it explicitly triggers a deprecation warning
    model = LogisticRegression(C=C, solver="lbfgs", max_iter=5000, class_weight=class_weight)
    model.fit(Ztr, ytr)
    return FittedProbe(
        name=f"{feature_set}{'[shuffled]' if shuffle_labels else ''}",
        feature_set=feature_set,
        blocks=blocks,
        C=C,
        n_components=None if comps is None else int(comps.shape[0]),
        layer=ds.meta.get("layer"),
        n_train_rows=int(train_mask.sum()),
        n_train_problems=int(len(set(ds.groups[train_mask].tolist()))),
        coef_norm=float(np.linalg.norm(model.coef_)),
        scaler=scaler,
        pca_components=comps,
        pca_mean=mean,
        model=model,
        shuffled_control=shuffle_labels,
    )


def grouped_cv_select_C(
    ds: Dataset,
    feature_set: str,
    *,
    train_mask: np.ndarray,
    n_folds: int = 5,
    n_components: int | None = DEFAULT_N_COMPONENTS,
    seed: int = 0,
) -> tuple[float, dict]:
    """Select the regularization strength by GROUPED cross-validation inside the training split.

    Folds are over problems, so no problem contributes rows to both a fold's fit and its evaluation.
    """
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold

    idx = np.flatnonzero(train_mask)
    groups = ds.groups[idx]
    y = ds.y.astype(int)[idx]
    uniq = sorted(set(groups.tolist()))
    n_folds = int(min(n_folds, len(uniq)))
    if n_folds < 2:
        raise ValueError(f"grouped CV needs at least 2 problems in the training split, got {len(uniq)}")

    scores: dict[float, list[float]] = {c: [] for c in C_GRID}
    gkf = GroupKFold(n_splits=n_folds)
    for tr_i, va_i in gkf.split(idx, y, groups):
        fold_train = np.zeros(len(ds), dtype=bool)
        fold_train[idx[tr_i]] = True
        Xva = ds.X(*FEATURE_SETS[feature_set])[idx[va_i]]
        yva = y[va_i]
        if len(set(yva.tolist())) < 2:
            continue
        for c in C_GRID:
            p = fit_probe(ds, feature_set, train_mask=fold_train, C=c,
                          n_components=n_components, seed=seed)
            scores[c].append(float(roc_auc_score(yva, p.predict_proba(Xva))))

    usable = {c: v for c, v in scores.items() if v}
    if not usable:
        raise ValueError(
            "no cross-validation fold had both classes present; the target is too rare to probe "
            "at this sample size (report this as a limitation rather than a result)"
        )
    mean_auc = {c: float(np.mean(v)) for c, v in usable.items()}
    best = max(mean_auc, key=lambda c: mean_auc[c])
    return best, {"mean_auc_by_C": mean_auc, "n_folds_used": len(next(iter(usable.values())))}


def evaluate(probe: FittedProbe, ds: Dataset, mask: np.ndarray) -> dict:
    """Discrimination and calibration on the masked rows, with the counts that make them readable."""
    from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

    X = ds.X(*probe.blocks)[mask]
    y = ds.y.astype(int)[mask]
    n_pos, n_neg = int(y.sum()), int((1 - y).sum())
    out = {
        "n_rows": int(mask.sum()),
        "n_problems": int(len(set(ds.groups[mask].tolist()))),
        "n_positive": n_pos,
        "n_negative": n_neg,
    }
    if n_pos == 0 or n_neg == 0:
        out.update(
            auc=float("nan"), average_precision=float("nan"), brier=float("nan"),
            reason=f"only one class present (pos={n_pos}, neg={n_neg}); discrimination undefined",
        )
        return out
    p = probe.predict_proba(X)
    out.update(
        auc=float(roc_auc_score(y, p)),
        average_precision=float(average_precision_score(y, p)),
        brier=float(brier_score_loss(y, p)),
        mean_predicted=float(p.mean()),
        base_rate=float(y.mean()),
    )
    return out


def paired_auc_difference(
    probe_a: FittedProbe,
    probe_b: FittedProbe,
    ds: Dataset,
    mask: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 0,
    ci: float = 0.95,
) -> dict:
    """AUC(b) - AUC(a) with a PROBLEM-level cluster bootstrap confidence interval.

    Resampling problems (not rows) is what makes the interval honest: the rows of one problem are
    highly dependent, and a row bootstrap would produce an interval several times too narrow.
    """
    from sklearn.metrics import roc_auc_score

    ya = ds.y.astype(int)[mask]
    pa = probe_a.predict_proba(ds.X(*probe_a.blocks)[mask])
    pb = probe_b.predict_proba(ds.X(*probe_b.blocks)[mask])
    groups = ds.groups[mask]
    uniq = np.array(sorted(set(groups.tolist())))
    if len(set(ya.tolist())) < 2:
        return {"delta_auc": float("nan"), "reason": "only one class present on the evaluation rows"}

    point = float(roc_auc_score(ya, pb) - roc_auc_score(ya, pa))
    g = np.random.default_rng(seed)
    index_by_group = {u: np.flatnonzero(groups == u) for u in uniq}
    deltas = []
    for _ in range(n_boot):
        pick = g.choice(len(uniq), size=len(uniq), replace=True)
        rows = np.concatenate([index_by_group[uniq[i]] for i in pick])
        yy = ya[rows]
        if len(set(yy.tolist())) < 2:
            continue
        deltas.append(float(roc_auc_score(yy, pb[rows]) - roc_auc_score(yy, pa[rows])))
    if len(deltas) < max(50, n_boot // 20):
        return {
            "delta_auc": point,
            "reason": f"only {len(deltas)} of {n_boot} bootstrap resamples had both classes; the "
                      "interval would not be meaningful at this sample size",
            "n_problems": int(len(uniq)),
        }
    lo, hi = np.quantile(deltas, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    return {
        "delta_auc": point,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "ci_level": ci,
        "n_boot_used": len(deltas),
        "n_problems": int(len(uniq)),
        "excludes_zero": bool(lo > 0 or hi < 0),
    }


def auc_with_ci(
    probe: FittedProbe,
    ds: Dataset,
    mask: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 0,
    ci: float = 0.95,
) -> dict:
    """A single ROC-AUC with a PROBLEM-level cluster-bootstrap interval.

    Pre-registered in EXPERIMENT_PLAN §11.3 item 4, using the same resampling rule as
    ``paired_auc_difference``: resample problems with replacement and take all of a problem's rows
    together. A row bootstrap would produce an interval several times too narrow, because one problem
    contributes many highly dependent rows.
    """
    from sklearn.metrics import roc_auc_score

    y = ds.y.astype(int)[mask]
    if len(set(y.tolist())) < 2:
        return {"auc": float("nan"), "reason": "only one class present on the evaluation rows",
                "n_rows": int(mask.sum())}
    p = probe.predict_proba(ds.X(*probe.blocks)[mask])
    groups = ds.groups[mask]
    uniq = np.array(sorted(set(groups.tolist())))
    idx_by_group = {u: np.flatnonzero(groups == u) for u in uniq}
    point = float(roc_auc_score(y, p))
    g = np.random.default_rng(seed)
    draws: list[float] = []
    for _ in range(n_boot):
        pick = g.choice(len(uniq), size=len(uniq), replace=True)
        rows = np.concatenate([idx_by_group[uniq[i]] for i in pick])
        yy = y[rows]
        if len(set(yy.tolist())) < 2:
            continue
        draws.append(float(roc_auc_score(yy, p[rows])))
    if len(draws) < max(50, n_boot // 20):
        return {"auc": point, "n_rows": int(mask.sum()), "n_problems": int(len(uniq)),
                "reason": f"only {len(draws)} of {n_boot} resamples had both classes present"}
    lo, hi = np.quantile(draws, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    return {"auc": point, "ci_low": float(lo), "ci_high": float(hi), "ci_level": ci,
            "n_rows": int(mask.sum()), "n_problems": int(len(uniq)), "n_boot_used": len(draws)}


def mean_difference_with_ci(
    values: Sequence[float],
    groups: Sequence[str],
    *,
    n_boot: int = 2000,
    seed: int = 0,
    ci: float = 0.95,
) -> dict:
    """Mean of a per-row quantity with a PROBLEM-level cluster-bootstrap interval.

    Pre-registered in EXPERIMENT_PLAN §11.3 item 4 for the calibration gap (reported confidence minus
    realized accuracy). Same clustering rule as everywhere else: the unit is the problem.
    """
    v = np.asarray(list(values), dtype=float)
    gr = np.asarray(list(groups), dtype=object)
    if v.size == 0:
        return {"mean": float("nan"), "reason": "no rows"}
    if v.size != gr.size:
        raise ValueError(f"values and groups differ in length: {v.size} vs {gr.size}")
    uniq = np.array(sorted(set(gr.tolist())))
    idx_by_group = {u: np.flatnonzero(gr == u) for u in uniq}
    point = float(np.mean(v))
    g = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        pick = g.choice(len(uniq), size=len(uniq), replace=True)
        rows = np.concatenate([idx_by_group[uniq[i]] for i in pick])
        draws.append(float(np.mean(v[rows])))
    lo, hi = np.quantile(draws, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    return {"mean": point, "ci_low": float(lo), "ci_high": float(hi), "ci_level": ci,
            "n_rows": int(v.size), "n_problems": int(len(uniq)), "n_boot": n_boot}


def select_layer(
    datasets_by_layer: dict[int, Dataset],
    feature_set: str,
    *,
    train_mask_fn,
    val_mask_fn,
    n_components: int | None = DEFAULT_N_COMPONENTS,
    seed: int = 0,
) -> tuple[int, dict]:
    """Choose the capture layer on the VALIDATION split, never on test (charter section 8)."""
    results: dict[int, float] = {}
    detail: dict[int, dict] = {}
    for layer, ds in sorted(datasets_by_layer.items()):
        tr, va = train_mask_fn(ds), val_mask_fn(ds)
        C, cvinfo = grouped_cv_select_C(ds, feature_set, train_mask=tr,
                                        n_components=n_components, seed=seed)
        probe = fit_probe(ds, feature_set, train_mask=tr, C=C,
                          n_components=n_components, seed=seed)
        ev = evaluate(probe, ds, va)
        results[layer] = ev.get("auc", float("nan"))
        detail[layer] = {"C": C, "val": ev, "cv": cvinfo}
    finite = {k: v for k, v in results.items() if np.isfinite(v)}
    if not finite:
        raise ValueError("no layer produced a finite validation AUC; report this as a limitation")
    best = max(finite, key=lambda k: finite[k])
    return best, {"val_auc_by_layer": results, "detail": detail, "selected": best}
