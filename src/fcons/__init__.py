"""fcons — Recovering from False Consensus in AI Agent Groups.

NEURO 240 / PHYS 240, Fall 2026. See PROJECT_CHARTER.md for the frozen specification.

Module map (charter §10):
    config        frozen dataclasses + canonical hashing for every configuration
    rng           deterministic seed derivation (no global RNG state anywhere)
    task          hidden-state/observation generation, label randomization, split assignment
    evidence      exact Bayesian log-odds reference, deduplication, decision rules
    prompts       prompt construction from an agent view (the only path to model input)
    model         frozen-model inference backend (one loaded copy, batched contexts)
    activations   pre-answer hidden-state capture
    communication synchronous rounds, message routing, injected-message conditions
    interventions reassessment policies and their information restrictions
    metrics       consensus, recovery, calibration, entropy definitions
    reporting     tables and figures from saved data only
    store         idempotent, checkpointed, single-writer run store
    cli           command-line entry points
"""

__version__ = "0.1.0"
