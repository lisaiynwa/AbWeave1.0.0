#!/usr/bin/env bash
# Reconstruct a fresh prefix from actual conda package URLs and pip-only versions.
set -euo pipefail
P=${1:?Usage: bash install_allatom_replay.sh NEW_PREFIX CONDA_EXPLICIT PACKAGE_JSON}
C=${2:?conda explicit file required}; J=${3:?conda list --json file required}
[[ ! -e "$P" ]] || { echo 'Use a fresh prefix'; exit 2; }
# Only the server owner should use unsanitized internal manifests.
conda create -y -p "$P" --file "$C"
"$P/bin/python" - "$J" "$P/abweave-pip-only.txt" <<'PY'
import json,re,sys
from pathlib import Path
r=[]
for x in json.load(open(sys.argv[1])):
    if x.get('channel')=='pypi' or x.get('build_string',x.get('build',''))=='pypi_0':
        n=x['name'];v=x['version'];assert re.fullmatch(r'[A-Za-z0-9_.-]+',n) and re.fullmatch(r'[A-Za-z0-9_.+!-]+',v);r.append(n+'=='+v)
Path(sys.argv[2]).write_text('\n'.join(r)+'\n');print('pip-only packages:',len(r))
PY
if grep -q '[[:alnum:]]' "$P/abweave-pip-only.txt"; then
    "$P/bin/python" -m pip install --no-deps --index-url https://pypi.org/simple --extra-index-url https://download.pytorch.org/whl/cu130 --timeout 180 --retries 10 -r "$P/abweave-pip-only.txt"
fi
LD_LIBRARY_PATH="$P/lib" "$P/bin/python" -m pip check
LD_LIBRARY_PATH="$P/lib" CUDA_VISIBLE_DEVICES='' "$P/bin/python" -I - <<'PY'
import math,importlib.metadata as m
import torch,numpy,pandas,scipy,openmm,pdbfixer
from openmm import unit
from openmm.app import ForceField
for n,v in {'torch':'2.11.0+cu130','numpy':'2.4.3','pandas':'3.0.1','scipy':'1.17.1','openmm':'8.5.0','pdbfixer':'1.12.0'}.items():
    actual=m.version(n);print(n,actual);assert actual==v,(n,actual,v)
ForceField('amber14-all.xml');s=openmm.System();s.addParticle(12);f=openmm.CustomExternalForce('1000*(x*x+y*y+z*z)');f.addParticle(0,[]);s.addForce(f);i=openmm.VerletIntegrator(.001*unit.picoseconds);c=openmm.Context(s,i,openmm.Platform.getPlatformByName('CPU'));c.setPositions([openmm.Vec3(1,0,0)]*unit.nanometer);openmm.LocalEnergyMinimizer.minimize(c);e=c.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole);assert math.isfinite(e) and abs(e)<1e-4;print('[PASS] fresh CPU all-atom environment')
PY
