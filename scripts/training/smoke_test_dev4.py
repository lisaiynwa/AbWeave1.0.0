#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Synthetic end-to-end regression test for the DEV4 preparation package."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
import types
from pathlib import Path

import pandas as pd

try:
    import torch
except ModuleNotFoundError:
    torch = None


TRAINING_DIR = Path(__file__).resolve().parent
SCRIPTS_ROOT = TRAINING_DIR.parent
DEVELOPABILITY_DIR = SCRIPTS_ROOT / "developability"
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))

SCRIPT_DIR = TRAINING_DIR
AA = "ACDEFGHIKLMNPQRSTVWY"

from developability.dev4_metrics import graph_pt_filename_mode


def run(*args: str) -> None:
    subprocess.run(
        [sys.executable, *map(str, args)],
        check=True,
        cwd=SCRIPTS_ROOT,
    )


def rotate(text: str, amount: int) -> str:
    amount %= len(text)
    return text[amount:] + text[:amount]


def collision_filename(sample_id: str) -> str:
    safe_stem = "".join(
        character
        if character.isascii() and (
            character.isalnum() or character in "_.-"
        )
        else "_"
        for character in sample_id
    ).strip("._")[:220]
    digest = hashlib.sha256(sample_id.encode("utf-8")).hexdigest()[:16]
    return f"{safe_stem[:195]}__sid_{digest}.pt"


def load_pt_folder_dataset_class():
    """Load the real trainer dataset with minimal model-module stubs."""
    if torch is None:
        raise RuntimeError("PyTorch is required for graph smoke tests")

    models_package = types.ModuleType("models")
    models_package.__path__ = []
    joint_module = types.ModuleType("models.joint_seq_struct_transformer")
    joint_module.JointSeqStructTransformerV35 = torch.nn.Module
    joint_module.MASK_TOKEN_ID = 21
    utils_package = types.ModuleType("utils")
    utils_package.__path__ = []
    structure_module = types.ModuleType("utils.structure_inputs_v35")
    structure_module.prepare_graph_inputs = lambda *args, **kwargs: None

    old_modules = {
        name: sys.modules.get(name)
        for name in (
            "models",
            "models.joint_seq_struct_transformer",
            "utils",
            "utils.structure_inputs_v35",
        )
    }
    sys.modules["models"] = models_package
    sys.modules["models.joint_seq_struct_transformer"] = joint_module
    sys.modules["utils"] = utils_package
    sys.modules["utils.structure_inputs_v35"] = structure_module
    try:
        module_path = TRAINING_DIR / "train_joint_transformer_split_aware_dev4.py"
        spec = importlib.util.spec_from_file_location(
            "xabgen_dev4_trainer_smoke",
            module_path,
        )
        if spec is None or spec.loader is None:
            raise RuntimeError(f"cannot load trainer module: {module_path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.PtFolderDataset
    finally:
        for name, previous in old_modules.items():
            if previous is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous


def make_graph_sample(sample_id: str, split: str, offset: int):
    if torch is None:
        raise RuntimeError("PyTorch is required for graph smoke tests")
    heavy = rotate(AA, offset)
    light = rotate(AA[::-1], offset + 2)
    h_regions = (
        ["HFR1"] * 2
        + ["HCDR1"] * 2
        + ["HFR2"] * 2
        + ["HCDR2"] * 2
        + ["HFR3"] * 3
        + ["HCDR3"] * 3
        + ["HFR4"] * 6
    )
    l_regions = (
        ["LFR1"] * 2
        + ["LCDR1"] * 2
        + ["LFR2"] * 2
        + ["LCDR2"] * 2
        + ["LFR3"] * 3
        + ["LCDR3"] * 3
        + ["LFR4"] * 6
    )
    return {
        "sample_id": sample_id,
        "split": split,
        "node_aa_str": list(heavy + light),
        "node_region_str": h_regions + l_regions,
        "chain_role_ids": torch.tensor(
            [0] * len(heavy) + [1] * len(light),
            dtype=torch.long,
        ),
        "node_label_aa": torch.tensor(
            [AA.index(residue) for residue in heavy + light],
            dtype=torch.long,
        ),
        "meta": {
            "pdb_id": sample_id,
            "source_database": "synthetic",
        },
    }


def make_sequence_row(sample_id: str, split: str, offset: int):
    heavy = rotate(AA + "ACDE", offset)
    light = rotate(AA[::-1] + "YWVT", offset + 1)
    return {
        "sample_id": sample_id,
        "split": split,
        "heavy_seq": heavy,
        "light_seq": light,
        "cdr_h1": heavy[2:4],
        "cdr_h2": heavy[6:8],
        "cdr_h3": heavy[11:14],
        "cdr_l1": light[2:4],
        "cdr_l2": light[6:8],
        "cdr_l3": light[11:14],
    }


def main() -> int:
    assert graph_pt_filename_mode(
        "graph_train",
        "graph_train",
    ) == "readable"
    test_collision_name = collision_filename("graph_test")
    assert graph_pt_filename_mode(
        Path(test_collision_name).stem,
        "graph_test",
    ) == "sid_hash"
    assert graph_pt_filename_mode(
        "graph_test__sid_0000000000000000",
        "graph_test",
    ) is None

    if torch is not None:
        run(
            TRAINING_DIR / "check_imports.py",
            "--scripts_root",
            SCRIPTS_ROOT,
        )

    with tempfile.TemporaryDirectory(prefix="xabgen_dev4_smoke_") as tmp:
        root = Path(tmp)
        if torch is None:
            oas_rows = [
                {
                    **make_sequence_row(
                        f"oas_{split}",
                        split,
                        10 + index * 3,
                    ),
                    "strict_component_id": f"oas_component_{split}",
                }
                for index, split in enumerate(("train", "val", "test"))
            ]
            oas_csv = root / "oas.csv"
            pd.DataFrame(oas_rows).to_csv(oas_csv, index=False)
            thera_rows = [
                {
                    **make_sequence_row(
                        f"thera_{split}",
                        split,
                        20 + index * 3,
                    ),
                    "pair_cluster_id": f"thera_component_{split}",
                    "is_approved": 1,
                    "is_active": 1,
                }
                for index, split in enumerate(("train", "val", "test"))
            ]
            thera_csv = root / "thera.csv"
            pd.DataFrame(thera_rows).to_csv(thera_csv, index=False)
            oas_dir = root / "oas_dev4"
            thera_dir = root / "thera_dev4"
            run(
                DEVELOPABILITY_DIR / "build_oas_dev4_table.py",
                "--oas_csv",
                oas_csv,
                "--out_dir",
                oas_dir,
                "--expected_counts",
                "train=1,val=1,test=1",
            )
            run(
                DEVELOPABILITY_DIR / "build_thera_dev4_table.py",
                "--thera_csv",
                thera_csv,
                "--out_dir",
                thera_dir,
                "--expected_counts",
                "train=1,val=1,test=1",
            )
            for path in (
                oas_dir / "oas_dev4_train_norm.json",
                thera_dir / "thera_dev4_train_norm.json",
            ):
                obj = json.loads(path.read_text())
                assert obj["fit_split"] == "train"
                assert obj["n_fit"] == 1
            print(
                "[PASS] DEV4 sequence/split/norm smoke test "
                "(graph PT test skipped: PyTorch unavailable)"
            )
            return 0

        graph_root = root / "graph"
        for index, split in enumerate(("train", "val", "test")):
            split_dir = graph_root / split
            split_dir.mkdir(parents=True)
            sample_id = f"graph_{split}"
            filename = (
                collision_filename(sample_id)
                if split == "test"
                else f"{sample_id}.pt"
            )
            torch.save(
                make_graph_sample(sample_id, split, index * 3),
                split_dir / filename,
            )

        oas_rows = [
            {
                **make_sequence_row(f"oas_{split}", split, 10 + index * 3),
                "strict_component_id": f"oas_component_{split}",
            }
            for index, split in enumerate(("train", "val", "test"))
        ]
        oas_csv = root / "oas.csv"
        pd.DataFrame(oas_rows).to_csv(oas_csv, index=False)

        thera_rows = [
            {
                **make_sequence_row(
                    f"thera_{split}",
                    split,
                    20 + index * 3,
                ),
                "pair_cluster_id": f"thera_component_{split}",
                "is_approved": 1,
                "is_active": 1,
            }
            for index, split in enumerate(("train", "val", "test"))
        ]
        thera_csv = root / "thera.csv"
        pd.DataFrame(thera_rows).to_csv(thera_csv, index=False)

        dev4_root = root / "dev4"
        graph_dir = dev4_root / "graph"
        oas_dir = dev4_root / "oas"
        thera_dir = dev4_root / "thera"
        run(
            DEVELOPABILITY_DIR / "build_graph_dev4_table.py",
            "--graph_root",
            graph_root,
            "--out_dir",
            graph_dir,
            "--expected_counts",
            "train=1,val=1,test=1",
        )
        run(
            DEVELOPABILITY_DIR / "build_oas_dev4_table.py",
            "--oas_csv",
            oas_csv,
            "--out_dir",
            oas_dir,
            "--expected_counts",
            "train=1,val=1,test=1",
        )
        run(
            DEVELOPABILITY_DIR / "build_thera_dev4_table.py",
            "--thera_csv",
            thera_csv,
            "--out_dir",
            thera_dir,
            "--expected_counts",
            "train=1,val=1,test=1",
        )
        run(
            DEVELOPABILITY_DIR / "audit_dev4_inputs.py",
            "--graph_root",
            graph_root,
            "--graph_dev4_csv",
            graph_dir / "graph_dev4.csv",
            "--graph_norm_json",
            graph_dir / "graph_dev4_train_norm.json",
            "--oas_csv",
            oas_csv,
            "--oas_dev4_csv",
            oas_dir / "oas_dev4.csv",
            "--oas_norm_json",
            oas_dir / "oas_dev4_train_norm.json",
            "--thera_csv",
            thera_csv,
            "--thera_dev4_csv",
            thera_dir / "thera_dev4.csv",
            "--thera_norm_json",
            thera_dir / "thera_dev4_train_norm.json",
            "--out_dir",
            dev4_root / "audit",
            "--expected_graph_counts",
            "train=1,val=1,test=1",
            "--expected_oas_counts",
            "train=1,val=1,test=1",
            "--expected_thera_counts",
            "train=1,val=1,test=1",
        )

        materialized = root / "graph_dev4_pt"
        run(
            DEVELOPABILITY_DIR / "materialize_graph_dev4_pt.py",
            "--graph_root",
            graph_root,
            "--graph_dev4_csv",
            graph_dir / "graph_dev4.csv",
            "--out_root",
            materialized,
        )
        sample = torch.load(
            materialized / "train" / "graph_train.pt",
            map_location="cpu",
            weights_only=False,
        )
        assert sample["dev4_targets"].shape == (4,)
        assert bool(torch.isfinite(sample["dev4_targets"]).all())
        assert (
            materialized / "test" / collision_filename("graph_test")
        ).is_file()

        audit = json.loads(
            (dev4_root / "audit" / "dev4_input_audit.json").read_text()
        )
        assert audit["audit_passed"] is True
        assert audit["problems"] == []
        assert audit["graph"]["source"]["filename_mapping_counts"] == {
            "readable": 2,
            "sid_hash": 1,
        }

        dataset_class = load_pt_folder_dataset_class()
        test_dataset = dataset_class(
            str(graph_root / "test"),
            split="test",
            graph_dev4_csv=str(graph_dir / "graph_dev4.csv"),
        )
        loaded = test_dataset[0]
        assert loaded["sample_id"] == "graph_test"
        assert loaded["dev4_targets"].shape == (4,)
        assert bool(torch.isfinite(loaded["dev4_targets"]).all())
    print("[PASS] DEV4 synthetic end-to-end smoke test")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
