#!/usr/bin/env python3
from __future__ import annotations

VARIANTS = {
    "full": {
        "use_pair_context": True,
        "use_global_context": True,
        "uniform_design_ce": False,
        "recycle_steps": 3,
        "disable_oas": False,
        "disable_pair_distance": False,
        "disable_interface_aux": False,
        "description": "Matched full AbWeave control.",
    },
    "node_only": {
        "use_pair_context": False,
        "use_global_context": False,
        "uniform_design_ce": False,
        "recycle_steps": 3,
        "disable_oas": False,
        "disable_pair_distance": False,
        "disable_interface_aux": False,
        "description": "Node-only sparse-neighborhood encoder; pair/global dynamic context bypassed.",
    },
    "node_pair": {
        "use_pair_context": True,
        "use_global_context": False,
        "uniform_design_ce": False,
        "recycle_steps": 3,
        "disable_oas": False,
        "disable_pair_distance": False,
        "disable_interface_aux": False,
        "description": "Node+pair encoder; global dynamic context bypassed.",
    },
    "recycle1": {
        "use_pair_context": True,
        "use_global_context": True,
        "uniform_design_ce": False,
        "recycle_steps": 1,
        "disable_oas": False,
        "disable_pair_distance": False,
        "disable_interface_aux": False,
        "description": "One recycle instead of three.",
    },
    "no_interface": {
        "use_pair_context": True,
        "use_global_context": True,
        "uniform_design_ce": True,
        "recycle_steps": 3,
        "disable_oas": False,
        "disable_pair_distance": False,
        "disable_interface_aux": True,
        "description": "Uniform design CE and contact/paratope auxiliary losses disabled.",
    },
    "no_oas": {
        "use_pair_context": True,
        "use_global_context": True,
        "uniform_design_ce": False,
        "recycle_steps": 3,
        "disable_oas": True,
        "disable_pair_distance": False,
        "disable_interface_aux": False,
        "description": "No OAS pretraining, OAS batches, OAS KL prior, or OAS DEV4 branch.",
    },
    "no_pairdist": {
        "use_pair_context": True,
        "use_global_context": True,
        "uniform_design_ce": False,
        "recycle_steps": 3,
        "disable_oas": False,
        "disable_pair_distance": True,
        "disable_interface_aux": False,
        "description": "Intra-CDR pair-distance loss disabled.",
    },
}

def get_variant(name: str):
    if name not in VARIANTS:
        raise KeyError(f"Unknown ablation variant {name!r}; choices={sorted(VARIANTS)}")
    return dict(VARIANTS[name])
