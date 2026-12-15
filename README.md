# Talking Buys Agreement, Not Accuracy

Code and experiment data for a study in which six agents sharing one frozen language model (Qwen3-4B) debated hidden-answer problems from private noisy evidence, finding that talking raised unanimity by up to 43 points without improving accuracy, that probes on the agents' activations decoded their evidence but predicted answer changes no better than the visible conversation, and that scheduled second opinions fixed no wrong groups and broke some right ones.

## What each file does

**`src/fcons/`** (the package)

| file | what it does |
|---|---|
| `task.py` | generates problems: a hidden binary answer and each agent's noisy private readings |
| `evidence.py` | exact Bayesian log-odds for any set of readings (the ideal observer) |
| `prompts.py` | builds each agent's prompt and parses its reply (reason, answer, confidence) |
| `communication.py` | runs the synchronous rounds and routes messages for each condition |
| `model.py` | loads one frozen copy of the model and serves all six agents from it |
| `runner.py` | runs the experiment: builds the problem set, runs trajectories, resumes after interruption |
| `store.py` | checkpointed, single-writer storage of run records |
| `records.py` | the record formats the runner writes |
| `config.py` | frozen configuration objects and their hashes |
| `rng.py` | deterministic seed derivation |
| `activations.py` | captures hidden-state activations and assembles them into features |
| `features.py` | behavioural, evidence and activation feature sets for probes and policies |
| `metrics.py` | outcome definitions (correct majority, unanimity, false consensus) |
| `analysis.py` | behavioural analysis of a run, with problem-level bootstrap intervals |
| `probes.py` | regularized linear probes on frozen activations, and the nested comparisons |
| `probe_analysis.py` | builds probe datasets from a run and evaluates them |
| `interventions.py` | the second-opinion (reassessment) policies |
| `policy_analysis.py` | runs and scores the policies, including the learned triggers |
| `reporting.py` | figures from saved results |
| `model_check.py` | checks that the real model understands the task before any run |
| `mock.py` | a deterministic fake model, used only by the tests |
| `cli.py` | command-line entry point (`python -m fcons.cli --help`) |

**`scripts/`**

| file | what it does |
|---|---|
| `setup_env.sh` | creates the Python 3.13 environment from `requirements.lock` (needs `uv`) |
| `download_model.py` | downloads the pinned Qwen3-4B weights into `hf_cache/` (7.5 GiB) |
| `pilot_wording.py`, `pilot_matrix.py` | the two pilot runs that fixed prompt wording and task difficulty |
| `bench_batch.py`, `bench_sustained.py` | throughput benchmarks used to plan compute |
| `interruption_test.py` | kills and resumes a mock run and checks the records are identical |
| `final_pipeline.py` | validation-only selections, then the held-out probe and policy analyses (it checks the recorded pre-registration hashes first) |
| `freeze.py` | records the pre-registration hashes before the test split is run |
| `multiplicity.py` | Bonferroni-adjusted intervals for the main claims |
| `shuffled_null.py` | repeats the shuffled-label probe control over many permutations |
| `exploratory_extras.py` | extra descriptive analyses not in the pre-registered plan |
| `audit_record.py` | recomputes every outcome from the raw answers and compares |
| `reconcile_budget.py` | recomputes device time from the raw response records |
| `flatten_results.py` | prints every number in the result files |

**Data**

| path | contents |
|---|---|
| `results/main_v1/` | all results of the main study (behavioural, probes, policies, selections, controls) |
| `results/pilot_dev2/` | results of the second pilot |
| `runs/main_v1/` | the main study's problems, hidden answers, run metadata and checkpoint |
| `runs/pilot_dev2/` | the second pilot's full records (problems, answers, responses, trajectories) |
| `runs/manifest.json` | every run, its file hashes and sizes, and device time used |

The main study's raw model responses (138 MB) and activations (701 MB) are too large for this repository. `runs/manifest.json` lists their hashes.

**Other**: `tests/` (CPU test suite), `pyproject.toml` (package definition), `requirements.lock` (exact package versions).

## How to run

```bash
bash scripts/setup_env.sh            # create .venv and install
source .venv/bin/activate

pytest -q                            # tests, no model needed (about 2 minutes)
python scripts/interruption_test.py  # kill-and-resume check, no model needed
```

To rerun the experiment (Apple Silicon with PyTorch MPS, about 15 device-hours on an M3 Max):

```bash
python scripts/download_model.py
python -m fcons.cli model-check

C=ordinary,inject_wrong,inject_right,independent_vote,independent_update
python -u -m fcons.cli --conditions $C run --run-id main_v1 --splits train,val,test
python -m fcons.cli analyze --run-id main_v1     # behavioural results -> results/main_v1/behavioural.json
```

Every run command is resumable. It skips work whose output already exists and continues from `runs/<run_id>/checkpoint.json`.
