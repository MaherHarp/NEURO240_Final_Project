#!/bin/bash
# Recreate the project environment from scratch. Idempotent.
set -euo pipefail
cd "$(dirname "$0")/.."
echo "== free disk before =="; df -h . | tail -1
if ! command -v uv >/dev/null 2>&1; then
  echo "uv not found. Install with: curl -LsSf https://astral.sh/uv/install.sh | sh" >&2
  exit 1
fi
[ -d .venv ] || uv venv --python 3.13 .venv
# Keep every model download inside the project so it is git-ignored and easy to account for.
export HF_HOME="$(pwd)/hf_cache"
if [ -f requirements.lock ]; then
  echo "== installing from requirements.lock =="
  uv pip install --python .venv/bin/python -r requirements.lock
else
  echo "== resolving dependencies (no lock yet) =="
  uv pip install --python .venv/bin/python \
    "numpy>=1.26" "scipy>=1.11" "scikit-learn>=1.4" "pandas>=2.2" "matplotlib>=3.8" \
    "torch>=2.4" "transformers>=4.51" "accelerate>=0.30" "safetensors>=0.4" \
    "huggingface-hub>=0.23" "tqdm>=4.66" "pytest>=8.0" "pytest-timeout>=2.3"
  uv pip freeze --python .venv/bin/python | grep -v "^-e " > requirements.lock
  echo "== wrote requirements.lock =="
fi
uv pip install --python .venv/bin/python -e . --no-deps
echo "== free disk after =="; df -h . | tail -1
.venv/bin/python -c "
import sys, torch, transformers, sklearn, numpy
print('python     ', sys.version.split()[0])
print('torch      ', torch.__version__)
print('transformers', transformers.__version__)
print('sklearn    ', sklearn.__version__)
print('numpy      ', numpy.__version__)
print('mps available:', torch.backends.mps.is_available(), '| built:', torch.backends.mps.is_built())
"
