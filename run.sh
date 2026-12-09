#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export HF_HOME="${HF_HOME:-$PWD/.cache_hf}"
export TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_XET=1
if [[ ! -x .venv_hw3/bin/python ]]; then
  python -m venv --system-site-packages .venv_hw3
fi
PYTHON_BIN="$PWD/.venv_hw3/bin/python"
"$PYTHON_BIN" -c 'import torch; print(torch.__version__); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
"$PYTHON_BIN" -m pip --isolated install --index-url https://pypi.org/simple -r requirements.txt
"$PYTHON_BIN" -u run_hw3.py "$@" 2>&1 | tee -a run.log
