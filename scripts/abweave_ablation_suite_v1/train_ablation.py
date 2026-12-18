#!/usr/bin/env python3
"""Thin wrapper around the exact production AbWeave trainer."""
from __future__ import annotations
import argparse, importlib.util, sys
from pathlib import Path
import torch.nn.functional as F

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

# ABWEAVE_RECYCLE1_STAGE2_INIT_COMPAT_V1
# Scoped to the ablation-only wrapper; the production trainer is never edited.
def _abweave_recycle1_checkpoint_validator(original_validate, variant):
    """Allow only recycle1 Stage2 OAS initialization to change recycle 3 -> 1.

    The compatibility is checked in memory, never written into the checkpoint.
    All other architecture keys are checked by the original validator.
    The production weight loader still uses strict=True, so mismatched tensor
    keys/shapes are not silently ignored.
    """
    def validate(ckpt, args, checkpoint_path):
        if variant != "recycle1":
            return original_validate(ckpt, args, checkpoint_path)

        stage = getattr(args, "stage_name", None)
        source = getattr(args, "load_weights", None)
        init_stage2 = (
            stage == "02_joint_sabdab2"
            and source
            and Path(checkpoint_path).resolve() == Path(source).resolve()
            and not getattr(args, "resume_exact", None)
        )
        if not init_stage2:
            return original_validate(ckpt, args, checkpoint_path)

        # A variant's Stage2 is allowed to initialize ONLY from Stage1 OAS.
        if "01_oas_cdr_pretrain" not in Path(checkpoint_path).parts:
            raise RuntimeError(
                "STOP: recycle1 Stage2 expects an OAS Stage1 checkpoint "
                "under 01_oas_cdr_pretrain, not " + str(checkpoint_path)
            )
        cfg = ckpt.get("config") if isinstance(ckpt, dict) else None
        if not isinstance(cfg, dict) or "recycle_steps" not in cfg:
            raise RuntimeError(
                "STOP: recycle1 Stage2 OAS checkpoint has no verified "
                "recycle_steps config"
            )

        if cfg["recycle_steps"] == 3 and getattr(args, "recycle_steps", None) == 1:
            if getattr(args, "allow_partial_checkpoint", False):
                raise RuntimeError(
                    "STOP: recycle1 initialization requires strict weight loading; "
                    "do not pass --allow_partial_checkpoint"
                )
            # Shallow-copy dictionaries only. Original checkpoint and tensors
            # are not modified, and the checkpoint is not saved back to disk.
            checked_ckpt = dict(ckpt)
            checked_ckpt["config"] = dict(cfg)
            checked_ckpt["config"]["recycle_steps"] = 1
            original_validate(checked_ckpt, args, checkpoint_path)
            print(
                "[ABLATION-COMPAT] recycle1 Stage2 OAS init: "
                "recycle_steps 3 -> 1 allowed; other architecture checks "
                "and strict state_dict loading remain enabled",
                flush=True,
            )
            return

        # No other mismatch is exempted.
        return original_validate(ckpt, args, checkpoint_path)

    return validate

def main():
    pre=argparse.ArgumentParser(add_help=False)
    pre.add_argument("--base-trainer",required=True)
    pre.add_argument("--variant",required=True)
    known,rest=pre.parse_known_args()
    cfg=get_variant(known.variant)
    if not Path(known.base_trainer).is_file():
        raise SystemExit(f"STOP: base trainer not found: {known.base_trainer}")

    sys.argv=[sys.argv[0]]+rest
    base=load_module(known.base_trainer,"_abweave_production_trainer")
    for fn in ["parse_args","make_model","weighted_design_ce","main"]:
        if not hasattr(base,fn):
            raise SystemExit(f"STOP: production trainer lacks {fn}")

    orig_parse=base.parse_args
    orig_make=base.make_model
    orig_ce=base.weighted_design_ce

    base.validate_checkpoint_architecture = _abweave_recycle1_checkpoint_validator(
        base.validate_checkpoint_architecture, known.variant
    )

    def parse_patched():
        args=orig_parse()
        args.ablation_variant=known.variant
        args.ablation_use_pair_context=bool(cfg["use_pair_context"])
        args.ablation_use_global_context=bool(cfg["use_global_context"])
        args.ablation_uniform_design_ce=bool(cfg["uniform_design_ce"])
        args.ablation_disable_oas=bool(cfg["disable_oas"])
        args.ablation_disable_pair_distance=bool(cfg["disable_pair_distance"])
        args.ablation_disable_interface_aux=bool(cfg["disable_interface_aux"])

        if known.variant=="recycle1":
            args.recycle_steps=1
        elif int(getattr(args,"recycle_steps",3)) != int(cfg["recycle_steps"]):
            raise RuntimeError(
                f"STOP: {known.variant} requires recycle_steps={cfg['recycle_steps']}, "
                f"got {getattr(args,'recycle_steps',None)}"
            )

        if cfg["disable_interface_aux"]:
            args.lambda_contact=0.0
            args.lambda_paratope=0.0
        if cfg["disable_pair_distance"]:
            args.lambda_pair_dist=0.0
        if cfg["disable_oas"]:
            args.oas_weight=0.0
            args.oas_steps_per_epoch=0
            args.lambda_oas_prior=0.0
            args.lambda_oas_dev4=0.0
            args.oas_cdr_csv=None
            args.oas_dev4_csv=None
            args.oas_dev4_norm_json=None
            args.oas_prior_json=None
        return args

    def make_patched(args,device):
        m=orig_make(args,device)
        return configure_model(
            m,
            use_pair_context=cfg["use_pair_context"],
            use_global_context=cfg["use_global_context"],
        )

    def uniform_ce(logits,targets,design_mask,region_str=None,epitope_distance=None):
        if design_mask.sum()==0:
            return logits.new_tensor(0.0)
        return F.cross_entropy(logits[design_mask],targets[design_mask])

    base.parse_args=parse_patched
    base.make_model=make_patched
    base.weighted_design_ce=uniform_ce if cfg["uniform_design_ce"] else orig_ce
    print(f"[ABLATION] variant={known.variant}")
    print(f"[ABLATION] definition={cfg}")
    base.main()

if __name__=="__main__":
    main()
