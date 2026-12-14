"""A deterministic mock backend. **For software tests and pipeline smoke checks only.**

Charter §10: "Mock backends are allowed only for software tests. Keep test fixtures visibly separate
from experimental data." Two guards enforce that here:

* every mock run id must start with ``mock_`` (``assert_mock_run_id``), and
* ``MockBackend`` sets ``is_mock=True`` on its identity record, which the analysis entry points
  refuse unless explicitly told to allow mock data.

The mock is a *pure function of the prompt*, so it is reproducible and exercises the real caching,
parsing, routing and resume paths without pretending to be a scientific result. It reads the two
labels out of the prompt and answers with a weighted vote over the accuracies it can see — enough
structure to produce consensus, disagreement and occasional parse failures.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

MOCK_PREFIX = "mock_"


def assert_mock_run_id(run_id: str) -> None:
    if not run_id.startswith(MOCK_PREFIX):
        raise ValueError(
            f"a mock-backend run id must start with {MOCK_PREFIX!r} so mock output can never be "
            f"mistaken for experimental data; got {run_id!r}"
        )


@dataclass(frozen=True)
class MockIdentity:
    model_id: str = "mock/deterministic-v1"
    revision: str = "mock"
    tokenizer_sha: str = "mock"
    n_hidden_layers: int = 4
    hidden_size: int = 16
    is_mock: bool = True


@dataclass(frozen=True)
class MockResult:
    text: str
    n_prompt_tokens: int
    n_output_tokens: int
    finish_reason: str
    prompt_token_ids_sha: str
    pre_answer_token_index: int
    seed_used: int
    batch_composition: str
    device_seconds: float


_OPT_RE = re.compile(r"ANSWER: <([A-Z0-9\-]+) or ([A-Z0-9\-]+)>")
_READ_RE = re.compile(r"(?:indicates|reports) ([A-Z0-9\-]+) \(accuracy ([0-9.]+)%\)")
_PEER_RE = re.compile(r"- Analyst A\d: ([A-Z0-9\-]+) \(confidence ([0-9.]+)%\)")


class MockBackend:
    """Deterministic pseudo-agent. Not a model; not a scientific result."""

    def __init__(self, *, parse_failure_rate: float = 0.03, peer_weight: float = 0.9):
        self.identity = MockIdentity()
        self.parse_failure_rate = parse_failure_rate
        self.peer_weight = peer_weight
        self.device_seconds = 0.0
        self.capture_seconds = 0.0

    @property
    def decode_hash(self) -> str:
        return "mockdecode"

    def _one(self, prompt: str, seed: int) -> MockResult:
        m = _OPT_RE.search(prompt)
        if not m:
            raise ValueError("mock backend could not find the option line in the prompt")
        opt_a, opt_b = m.group(1), m.group(2)
        score = 0.0
        for lab, acc in _READ_RE.findall(prompt):
            w = float(acc) / 100.0
            s = (w - 0.5) * 2.0
            score += s if lab == opt_b else -s
        for lab, conf in _PEER_RE.findall(prompt):
            s = (float(conf) / 100.0 - 0.5) * 2.0 * self.peer_weight
            score += s if lab == opt_b else -s
        h = int(hashlib.blake2b(f"{prompt}|{seed}".encode(), digest_size=8).hexdigest(), 16)
        jitter = ((h % 1000) / 1000.0 - 0.5) * 0.6
        score += jitter
        label = opt_b if score > 0 else opt_a
        conf = int(50 + min(49, round(abs(score) * 28)))
        if (h >> 20) % 1000 < int(self.parse_failure_rate * 1000):
            text = "I am not sure which classification applies."
        else:
            text = f"ANSWER: {label}\nCONFIDENCE: {conf}\nREASON: weighted the accuracies I can see"
        n_tok = max(1, len(prompt) // 4)
        return MockResult(
            text=text,
            n_prompt_tokens=n_tok,
            n_output_tokens=len(text) // 4,
            finish_reason="eos",
            prompt_token_ids_sha=hashlib.blake2b(prompt.encode(), digest_size=16).hexdigest(),
            pre_answer_token_index=n_tok - 1,
            seed_used=seed,
            batch_composition="mock",
            device_seconds=0.0,
        )

    def generate(self, prompts, seed: int, capture: bool = False):
        results = [self._one(p, seed) for p in prompts]
        if not capture:
            return results, None, None
        acts, layers, _ = self.capture(prompts)
        return results, acts, layers

    def capture(self, prompts):
        """Deterministic pseudo-activations with the right shape and a real signal in them.

        The first dimensions encode the prompt's evidence score, so probe tests on mock data are
        not vacuous; everything else is deterministic noise.
        """
        import numpy as np

        rows = []
        for p in prompts:
            r = self._one(p, 0)
            g = np.random.default_rng(int(r.prompt_token_ids_sha[:8], 16))
            base = g.standard_normal((self.identity.n_hidden_layers, self.identity.hidden_size))
            sig = 1.0 if "ANSWER: " in r.text and r.text.split("\n")[0].endswith(_OPT_RE.search(p).group(2)) else -1.0
            base[:, 0] += 2.0 * sig
            rows.append(base.astype(np.float16))
        return np.stack(rows, axis=0), tuple(range(1, self.identity.n_hidden_layers + 1)), 0.0
