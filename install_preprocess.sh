#!/usr/bin/env bash
set -euo pipefail
P=${1:?Usage: bash install_preprocess.sh NEW_PREFIX [cpu|cu128]}
W=${2:-cu128}
[[ ! -e "$P" ]] || { echo 'Use a fresh prefix'; exit 2; }
[[ "$W" == cpu || "$W" == cu128 ]] || exit 2
micromamba create -y -p "$P" --override-channels -c conda-forge -c bioconda python=3.11 pip anarci hmmer gemmi biopython numpy pandas scipy
"$P/bin/python" -m pip install torch==2.10.0 --index-url "https://download.pytorch.org/whl/$W" --timeout 180 --retries 10
"$P/bin/python" -m pip install fair-esm==2.0.0 --index-url https://pypi.org/simple --timeout 180 --retries 10
cat > "$P/bin/abweave-python" <<'SH'
#!/usr/bin/env bash
set -euo pipefail
PREFIX="$(cd "$(dirname "$0")/.." && pwd)"
export LD_LIBRARY_PATH="$PREFIX/lib"
export PATH="$PREFIX/bin:$PATH"
exec "$PREFIX/bin/python" "$@"
SH
chmod +x "$P/bin/abweave-python"
"$P/bin/abweave-python" -I -c 'from anarci import anarci; import esm,torch,numpy,pandas,scipy,Bio,gemmi; import shutil; assert shutil.which("hmmscan"); print("[PASS] preprocessing imports")'
"$P/bin/python" -m pip check
micromamba list -p "$P" --explicit > "$P/abweave-conda-explicit.txt"
"$P/bin/python" -m pip freeze > "$P/abweave-pip-freeze.txt"
