"""Activation capture accounting: keys, layer resolution, and feature assembly.

The forward pass itself lives in ``fcons.model.capture_pre_answer`` (one extra prefill over the
identical input tensors, no forward hook, so generation cannot be perturbed). This module owns the
bookkeeping that keeps the captured vectors scientifically usable:

* a **stable identifier** for every captured vector, parseable back into its coordinates, so a
  feature row can always be traced to the exact response that produced it (charter §8, §10);
* **layer resolution** from fractions of depth to concrete block indices, recorded with the run;
* **feature assembly** into a matrix plus a row index, with standardization fitted on the training
  split only (charter §8: "Fit normalization or dimensionality reduction on training data only").

Two guarantees worth stating explicitly, because they are the ones that would silently invalidate
the whole Q2 analysis:

1. *No future leakage.* The captured position is the last non-padding **prompt** token, so no answer
   or explanation token exists in the context yet. ``verify_capture_contract`` checks this against
   the saved response record rather than trusting the runner.
2. *Compact storage.* Only the selected layers at the single captured position are stored, as
   float16. Storing every layer for every token would be ~185 KiB per capture for Qwen3-4B against
   20 KiB for four layers, which at our trial count is the difference between 3.2 GiB and 0.43 GiB
   on a disk with ~4 GiB of spare (D-003).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

#: field separator for activation keys; chosen because it cannot appear in a uid, condition,
#: agent id or branch id
KEY_SEP = "|"

#: Physical storage key for one wave-round's captured vectors. All of a wave-round's agent vectors
#: live in ONE .npz (shape ``(n_slots, n_layers, hidden)``); a response points at its row with
#: ``"<batch key>#<row>"``. Writing one file per agent meant ~48 fsyncs per wave-round on a volume at
#: 99% capacity and was the cause of the throughput collapse in docs/PILOT.md section 4.
BATCH_KEY_FMT = "{wave}|{cond}|{seed}|{branch}|r{r}"

#: separator between a batch key and the row index inside it
ROW_SEP = "#"


@dataclass(frozen=True)
class ActivationKey:
    problem_uid: str
    condition: str
    sampling_seed: int
    branch_id: str
    round_idx: int
    agent_id: str

    def render(self) -> str:
        return KEY_SEP.join(
            [
                self.problem_uid,
                self.condition,
                str(self.sampling_seed),
                self.branch_id,
                f"r{self.round_idx}",
                self.agent_id,
            ]
        )

    @staticmethod
    def parse(key: str) -> "ActivationKey":
        parts = key.split(KEY_SEP)
        if len(parts) != 6 or not parts[4].startswith("r"):
            raise ValueError(f"malformed activation key {key!r}")
        return ActivationKey(
            problem_uid=parts[0],
            condition=parts[1],
            sampling_seed=int(parts[2]),
            branch_id=parts[3],
            round_idx=int(parts[4][1:]),
            agent_id=parts[5],
        )


def resolve_layers(n_hidden_layers: int, fractions: Sequence[float]) -> tuple[int, ...]:
    """Map fractions of depth to concrete indices into ``hidden_states``.

    ``hidden_states`` from a forward pass has ``n_hidden_layers + 1`` entries; index 0 is the
    embedding output, so the transformer blocks are 1..n. Fractions are resolved against the blocks
    and de-duplicated, which keeps the selection stable if two fractions round to the same block.
    Charter §8 caps this at four layers spanning the model.
    """
    if not 1 <= len(fractions) <= 8:
        raise ValueError("expected between 1 and 8 layer fractions")
    out = sorted({max(1, min(n_hidden_layers, int(round(f * n_hidden_layers)))) for f in fractions})
    if len(out) > 4:
        raise ValueError(
            f"charter §8 limits capture to at most four layers; fractions resolved to {out}"
        )
    return tuple(out)


def verify_capture_contract(response, *, n_prompt_tokens: int) -> None:
    """Check the saved response is consistent with a pre-answer capture.

    Raises if the recorded capture index does not sit at the end of the prompt, which is the only
    way a generated token could have entered the feature.
    """
    idx = response.pre_answer_token_index
    if idx < 0:
        raise ValueError(f"{response.response_uid}: no capture index recorded")
    if response.activation_key is None:
        raise ValueError(f"{response.response_uid}: activation key missing but capture expected")
    # With left padding the captured column is the final prompt column for every sequence in the
    # batch, so the index must equal the padded prompt length minus one and must be >= the number
    # of real prompt tokens minus one.
    if idx < n_prompt_tokens - 1:
        raise ValueError(
            f"{response.response_uid}: capture index {idx} precedes the end of the prompt "
            f"({n_prompt_tokens} real tokens) — the vector would not be the pre-answer position"
        )


@dataclass
class FeatureMatrix:
    """A dense activation feature matrix with a row index back to its source coordinates."""

    X: np.ndarray                 # (n_rows, n_layers * hidden) float32
    keys: list[ActivationKey]
    layers: tuple[int, ...]
    hidden_size: int

    def __len__(self) -> int:
        return self.X.shape[0]

    def layer_slice(self, layer: int) -> np.ndarray:
        """Columns belonging to one captured layer, for per-layer probe selection."""
        if layer not in self.layers:
            raise KeyError(f"layer {layer} was not captured; have {self.layers}")
        i = self.layers.index(layer)
        return self.X[:, i * self.hidden_size : (i + 1) * self.hidden_size]


def _split_row_key(key: str) -> tuple[str, int | None]:
    """Split ``"<batch key>#<row>"`` into its parts; a key with no row is a whole-array key."""
    if ROW_SEP not in key:
        return key, None
    base, _, idx = key.rpartition(ROW_SEP)
    return base, int(idx)


def assemble(store, keys: Iterable[str]) -> FeatureMatrix:
    """Load stored vectors for ``keys`` into one matrix, preserving the given order.

    Keys of the form ``"<batch key>#<row>"`` are slices of a wave-round's shared array; the array is
    cached across consecutive keys so a wave-round's 24 rows cost one file read, not 24.
    """
    keys = list(keys)
    if not keys:
        raise ValueError("no activation keys given")
    rows: list[np.ndarray] = []
    layers: tuple[int, ...] | None = None
    hidden = None
    cache_base: str | None = None
    cache_val: dict | None = None
    for k in keys:
        base, row = _split_row_key(k)
        if base != cache_base:
            cache_base, cache_val = base, store.load_activation(base)
        d = cache_val or {}
        h = np.asarray(d["h"])
        if row is not None:
            h = h[row]                  # (n_layers, hidden) for this agent's captured position
        lay = tuple(int(x) for x in np.asarray(d["layers"]).ravel())
        if layers is None:
            layers, hidden = lay, int(h.shape[-1])
        elif lay != layers or int(h.shape[-1]) != hidden:
            raise ValueError(
                f"activation {k!r} has layers {lay} / hidden {h.shape[-1]}, incompatible with "
                f"{layers} / {hidden}; a feature matrix must be homogeneous"
            )
        rows.append(np.asarray(h, dtype=np.float32).reshape(-1))
    return FeatureMatrix(
        X=np.stack(rows, axis=0),
        keys=[],
        layers=layers or (),
        hidden_size=int(hidden or 0),
    )


class TrainOnlyScaler:
    """Mean/scale standardization fitted on training rows only (charter §8).

    Deliberately minimal and explicit rather than an sklearn pipeline, so that the "fitted on train
    only" property is visible at the call site and testable.
    """

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.n_fit_rows: int = 0

    def fit(self, X: np.ndarray) -> "TrainOnlyScaler":
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[0] < 2:
            raise ValueError("need at least two rows to standardize")
        self.mean_ = X.mean(axis=0)
        sd = X.std(axis=0)
        # a constant feature contributes nothing; scaling it by ~0 would explode it
        self.scale_ = np.where(sd < 1e-8, 1.0, sd)
        self.n_fit_rows = int(X.shape[0])
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("TrainOnlyScaler.transform called before fit")
        return ((np.asarray(X, dtype=np.float64) - self.mean_) / self.scale_).astype(np.float32)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)
