#!/usr/bin/env python3
"""Apply checkpoint-matched pair/global gates during production inference."""
from __future__ import annotations
import argparse, importlib.util, sys
from pathlib import Path
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from ablation_variants import get_variant
from ablation_runtime import configure_model

def load_module(path,name):
    spec=importlib.util.spec_from_file_location(name,str(Path(path).resolve()))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"STOP: cannot import {path}")
    mod=importlib.util.module_from_spec(spec); sys.modules[name]=mod; spec.loader.exec_module(mod)
    return mod

def main():
    pre=argparse.ArgumentParser(add_help=False)
    pre.add_argument("--base-infer",required=True)
    pre.add_argument("--variant",required=True)
    known,rest=pre.parse_known_args()
    cfg=get_variant(known.variant)
    if not Path(known.base_infer).is_file():
        raise SystemExit(f"STOP: base inference script missing: {known.base_infer}")

    p=argparse.ArgumentParser(add_help=False); p.add_argument("--checkpoint",required=True)
    ck,_=p.parse_known_args(rest)
    obj=torch.load(ck.checkpoint,map_location="cpu",weights_only=False)
    saved=obj.get("config",{}) if isinstance(obj,dict) else {}
    saved_variant=str(saved.get("ablation_variant",""))
    if saved_variant and saved_variant!=known.variant:
        raise SystemExit(
            f"STOP: checkpoint variant={saved_variant!r}, requested={known.variant!r}"
        )

    sys.argv=[sys.argv[0]]+rest
    base=load_module(known.base_infer,"_abweave_production_infer")
    if not hasattr(base,"build_model_from_checkpoint") or not hasattr(base,"main"):
        raise SystemExit("STOP: production inference API incompatible")
    orig=base.build_model_from_checkpoint

    def build_patched(*args,**kwargs):
        out=orig(*args,**kwargs)
        if not isinstance(out,tuple) or len(out)<3:
            raise RuntimeError("STOP: unexpected build_model_from_checkpoint return")
        m=out[0]
        configure_model(
            m,
            use_pair_context=cfg["use_pair_context"],
            use_global_context=cfg["use_global_context"],
        )
        return (m,)+tuple(out[1:])

    base.build_model_from_checkpoint=build_patched
    print(f"[ABLATION-INFER] variant={known.variant}")
    base.main()

if __name__=="__main__":
    main()
