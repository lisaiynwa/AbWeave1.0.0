#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PREFIX="${1:?Usage: bash install_core.sh /absolute/new/environment [cu128|cpu]}"
BUILD="${2:-cu128}"
[[ "$BUILD" == cu128 || "$BUILD" == cpu ]] || { echo "Choose cu128 or cpu" >&2; exit 2; }
[[ "$PREFIX" == /* ]] || { echo "Use an absolute environment path" >&2; exit 2; }
[[ ! -e "$PREFIX" ]] || { echo "Refusing to modify existing environment: $PREFIX" >&2; exit 2; }
MM="${MICROMAMBA_EXE:-micromamba}"
command -v "$MM" >/dev/null || { echo "Install micromamba first or manually use requirements-core.txt and the PyTorch wheel index." >&2; exit 2; }
# The exact Python version below was observed in the successful server-side core run.
# Fresh-environment certification requires the separate example test.
"$MM" create -y -p "$PREFIX" -c conda-forge "python=${ABWEAVE_PYTHON:-3.14.3}" pip
"$PREFIX/bin/python" -m pip install --index-url "https://download.pytorch.org/whl/$BUILD" 'torch==2.10.0'
"$PREFIX/bin/python" -m pip install -r "$HERE/requirements-core.txt"
"$PREFIX/bin/python" -m pip check
"$PREFIX/bin/python" -I -c 'import torch,numpy,pandas,scipy,Bio; print("torch",torch.__version__,"cuda",torch.cuda.is_available())'
"$PREFIX/bin/python" -m pip freeze > "$PREFIX/abweave-pip-freeze.txt"
echo "[INSTALL] Dependency installation completed. Run the isolated example to certify the environment."
