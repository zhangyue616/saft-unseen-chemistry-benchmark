#!/usr/bin/env python3
"""End-to-end SAFT fine-tuning driver and deterministic 134-inorganic / 32-organic configuration matrix."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys
from typing import Iterable, Mapping

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

INORGANIC_ACTIVE_ELEMENTS = (3, 25, 27, 28, 8)  # Li, Mn, Co, Ni, O
ORGANIC_ACTIVE_ELEMENTS = (1, 6, 7, 8)  # H, C, N, O
WATER_ACTIVE_ELEMENTS = (1, 8)  # H, O

FORCE_LOSS_WEIGHT = 100.0
ENERGY_LOSS_WEIGHT = 1.0
DEFAULT_PROBE_COUNT = 256

SUPPORTED_METHODS = (
    "saft_anchor",
    "saft_anchor_l005",
    "saft_anchor_l02",
    "saft_anchor_l1",
    "saft_selected",
    "saft_noprobe",
    "saft_ns",
    "lpft",
    "lpft_anchor",
    "lpft_anchor_l005",
    "lpft_anchor_l02",
    "lpft_anchor_l1",
    "l2sp",
    "l2sp_selected",
    "l2sp_a0001",
    "l2sp_a001",
    "l2sp_a01",
    "l2sp_a1",
    "adamw",
    "adamw_001",
    "adamw_01",
    "lora",
    "replay",
    "wd0",
    "naive",
    "naive_replicate",
    "coupled",
)

TRUSTED_ARCHITECTURE_GLOBAL_PREFIXES = (
    "mace.",
    "MACE.",
    "e3nn.",
    "__torch__.e3nn.",
    "cuequivariance_torch.",
    "chgnet.",
    "sevenn.",
    "__torch__.sevenn.",
    "torch.",
    "torch ",
    "numpy.",
    "numpy ",
    "collections.",
    "collections ",
    "opt_einsum.",
    "builtins ",
    "__builtin__ ",
    "_codecs ",
)

_L2SP_METHOD_ALPHA = {
    "l2sp_a0001": 1e-4,
    "l2sp_selected": 1e-4,
    "l2sp_a001": 1e-3,
    "l2sp_a01": 1e-2,
    "l2sp_a1": 1e-1,
}

_LAMBDA_FORCE_BY_METHOD = {
    "saft_anchor_l005": 0.05,
    "saft_anchor_l02": 0.2,
    "saft_anchor_l1": 1.0,
    "saft_selected": 1.0,
    "lpft_anchor_l005": 0.05,
    "lpft_anchor_l02": 0.2,
    "lpft_anchor_l1": 1.0,
}

_ADAMW_DECAY_BY_METHOD = {
    "adamw_001": 1e-3,
    "adamw_01": 1e-2,
}


def _is_mace_architecture(architecture: str) -> bool:
    arch = architecture.lower()
    return arch.startswith("mace") or arch in {"mp0b3", "off23", "mpa0"}


def build_benchmark_run_grid() -> dict[str, list[dict]]:
    """Return the exact hyperparameter configurations for the 134 inorganic and 32 organic Pareto runs."""
    inorganic: list[dict] = []
    # MACE-MP-0b3 PBE seed 0 calibration and comparison grid (18 methods x {15, 75} epochs = 36 runs)
    pbe_s0_methods = [
        ("naive", {"optimizer": "adam", "amsgrad": True, "lr": 1e-4, "weight_decay": 5e-7}),
        ("wd0", {"optimizer": "adam", "amsgrad": True, "lr": 1e-4, "weight_decay": 0.0}),
        ("adamw_001", {"optimizer": "adamw", "amsgrad": True, "lr": 1e-4, "weight_decay": 1e-3}),
        ("adamw_01", {"optimizer": "adamw", "amsgrad": True, "lr": 1e-4, "weight_decay": 1e-2}),
        ("l2sp_a0001", {"optimizer": "adam", "amsgrad": True, "lr": 1e-4, "weight_decay": 5e-7, "l2sp_alpha": 1e-4}),
        ("l2sp_a001", {"optimizer": "adam", "amsgrad": True, "lr": 1e-4, "weight_decay": 5e-7, "l2sp_alpha": 1e-3}),
        ("l2sp_a01", {"optimizer": "adam", "amsgrad": True, "lr": 1e-4, "weight_decay": 5e-7, "l2sp_alpha": 1e-2}),
        ("l2sp_a1", {"optimizer": "adam", "amsgrad": True, "lr": 1e-4, "weight_decay": 5e-7, "l2sp_alpha": 1e-1}),
        ("lora", {"optimizer": "adam", "amsgrad": True, "lr": 1e-4, "weight_decay": 5e-7, "lora_rank": 4}),
        ("lpft", {"optimizer": "adam", "amsgrad": True, "lr": 1e-4, "weight_decay": 5e-7, "present_offset_weight_decay": 0.0, "warmup_epochs": 3}),
        ("replay", {"optimizer": "adam", "amsgrad": True, "lr": 1e-4, "weight_decay": 5e-7, "replay_ratio": "1:1"}),
        ("saft_anchor_l005", {"optimizer": "adam", "amsgrad": True, "lr": 1e-4, "weight_decay": 5e-7, "present_offset_weight_decay": 0.0, "lambda_force": 0.05}),
        ("saft_anchor_l02", {"optimizer": "adam", "amsgrad": True, "lr": 1e-4, "weight_decay": 5e-7, "present_offset_weight_decay": 0.0, "lambda_force": 0.2}),
        ("saft_anchor_l1", {"optimizer": "adam", "amsgrad": True, "lr": 1e-4, "weight_decay": 5e-7, "present_offset_weight_decay": 0.0, "lambda_force": 1.0}),
        ("saft_ns", {"optimizer": "adam", "amsgrad": True, "lr": 1e-4, "weight_decay": 5e-7, "present_offset_weight_decay": 0.0, "lambda_force": 0.0, "nullspace_coverage": 0.95}),
        ("lpft_anchor_l005", {"optimizer": "adam", "amsgrad": True, "lr": 1e-4, "weight_decay": 5e-7, "present_offset_weight_decay": 0.0, "lambda_force": 0.05, "warmup_epochs": 3}),
        ("lpft_anchor_l02", {"optimizer": "adam", "amsgrad": True, "lr": 1e-4, "weight_decay": 5e-7, "present_offset_weight_decay": 0.0, "lambda_force": 0.2, "warmup_epochs": 3}),
        ("lpft_anchor_l1", {"optimizer": "adam", "amsgrad": True, "lr": 1e-4, "weight_decay": 5e-7, "present_offset_weight_decay": 0.0, "lambda_force": 1.0, "warmup_epochs": 3}),
    ]
    for method, cfg in pbe_s0_methods:
        for epoch in (15, 75):
            inorganic.append({
                "architecture": "mp0b3",
                "functional": "pbe",
                "seed": 0,
                "epoch": epoch,
                "batch_size": 8,
                "force_weight": FORCE_LOSS_WEIGHT,
                "energy_weight": ENERGY_LOSS_WEIGHT,
                "method": method,
                **cfg,
            })

    # Remaining 12 architecture x functional x seed combinations x 4 core methods x 2 epochs = 96 runs
    # MACE uses AMSGrad (`amsgrad=True`); CHGNet and SevenNet-0 use standard Adam (`amsgrad=False`).
    core_four_base = [
        ("naive", {"optimizer": "adam", "lr": 1e-4, "weight_decay": 5e-7}),
        ("wd0", {"optimizer": "adam", "lr": 1e-4, "weight_decay": 0.0}),
        ("l2sp_selected", {"optimizer": "adam", "lr": 1e-4, "weight_decay": 5e-7, "l2sp_alpha": 1e-4}),
        ("saft_selected", {"optimizer": "adam", "lr": 1e-4, "weight_decay": 5e-7, "present_offset_weight_decay": 0.0, "lambda_force": 1.0}),
    ]
    for arch in ("mp0b3", "chgnet", "sevennet"):
        use_amsgrad = _is_mace_architecture(arch)
        for func in ("pbe", "r2scan"):
            seeds = (1, 2) if (arch == "mp0b3" and func == "pbe") else (0, 1)
            for seed in seeds:
                for method, cfg in core_four_base:
                    m_name = "coupled" if (method == "naive" and arch != "mp0b3") else method
                    for epoch in (15, 75):
                        inorganic.append({
                            "architecture": arch,
                            "functional": func,
                            "seed": seed,
                            "epoch": epoch,
                            "batch_size": 8,
                            "force_weight": FORCE_LOSS_WEIGHT,
                            "energy_weight": ENERGY_LOSS_WEIGHT,
                            "method": m_name,
                            "amsgrad": use_amsgrad,
                            **cfg,
                        })

    # Independent NVIDIA A100 80 GB GPU MACE-MP-0b3 PBE seed 1 naive replicate (2 epochs: 36 + 96 + 2 = 134 runs)
    for epoch in (15, 75):
        inorganic.append({
            "architecture": "mp0b3",
            "functional": "pbe",
            "seed": 1,
            "epoch": epoch,
            "batch_size": 8,
            "force_weight": FORCE_LOSS_WEIGHT,
            "energy_weight": ENERGY_LOSS_WEIGHT,
            "method": "naive_replicate",
            "optimizer": "adam",
            "amsgrad": True,
            "lr": 1e-4,
            "weight_decay": 5e-7,
        })

    # 32 organic MACE-OFF23 runs: 2 functionals (SPICE, ANI-2x) x 2 seeds (0, 1) x 4 methods x 2 epochs (15, 75) = 32
    organic: list[dict] = []
    for func in ("spice", "ani"):
        for seed in (0, 1):
            for method, cfg in core_four_base:
                for epoch in (15, 75):
                    organic.append({
                        "architecture": "off23",
                        "functional": func,
                        "seed": seed,
                        "epoch": epoch,
                        "batch_size": 8,
                        "force_weight": FORCE_LOSS_WEIGHT,
                        "energy_weight": ENERGY_LOSS_WEIGHT,
                        "method": method,
                        "amsgrad": True,
                        **cfg,
                    })

    # 20 force-only PBE liquid-water adaptation snapshots (`w_F = 100, w_E = 0`, batch size 8; 1,000 frames -> 125 steps/epoch, 7,500 steps at epoch 60):
    # 2 architectures (MACE-MPA-0, SevenNet-0) x 4 core methods x {15, 60} epochs on seed 0 (16 snapshots),
    # plus seed 1 epoch-60 replicates on naive/coupled and saft_selected across both architectures (4 snapshots).
    water_snapshots: list[dict] = []
    for arch in ("mpa0", "sevennet"):
        use_amsgrad_w = _is_mace_architecture(arch)
        for method, cfg in core_four_base:
            m_name = "coupled" if (method == "naive" and arch != "mpa0") else method
            for epoch in (15, 60):
                water_snapshots.append({
                    "architecture": arch,
                    "functional": "water_pbe",
                    "seed": 0,
                    "epoch": epoch,
                    "batch_size": 8,
                    "force_weight": FORCE_LOSS_WEIGHT,
                    "energy_weight": 0.0,
                    "method": m_name,
                    "amsgrad": use_amsgrad_w,
                    **cfg,
                })
        for method, cfg in core_four_base:
            if method not in {"naive", "saft_selected"}:
                continue
            m_name = "coupled" if (method == "naive" and arch != "mpa0") else method
            water_snapshots.append({
                "architecture": arch,
                "functional": "water_pbe",
                "seed": 1,
                "epoch": 60,
                "batch_size": 8,
                "force_weight": FORCE_LOSS_WEIGHT,
                "energy_weight": 0.0,
                "method": m_name,
                "amsgrad": use_amsgrad_w,
                **cfg,
            })

    # Separate three-factor SAFT zero-probe structural ablation controls (Table S16)
    ablation_controls = [
        {
            "architecture": arch,
            "functional": func,
            "seed": 0,
            "epoch": 75,
            "batch_size": 8,
            "force_weight": FORCE_LOSS_WEIGHT,
            "energy_weight": ENERGY_LOSS_WEIGHT,
            "method": "saft_noprobe",
            "optimizer": "adam",
            "amsgrad": True,
            "lr": 1e-4,
            "weight_decay": 5e-7,
            "present_offset_weight_decay": 0.0,
            "lambda_force": 0.0,
        }
        for arch, func in (("mp0b3", "r2scan"), ("off23", "spice"))
    ]
    return {
        "inorganic_134_runs": inorganic,
        "organic_32_runs": organic,
        "water_20_snapshots": water_snapshots,
        "three_factor_ablation_controls": ablation_controls,
    }


def _instantiate_loaded_parent_model(loaded, checkpoint_path: Path | str, architecture: str | None, device: str):
    """Ensure deserialized parent checkpoints resolve to a live `torch.nn.Module` across MACE, CHGNet, and SevenNet."""
    import torch

    if isinstance(loaded, torch.nn.Module):
        return loaded.to(device)
    if isinstance(loaded, Mapping):
        arch = (architecture or "").lower()
        if arch == "chgnet":
            from chgnet.model import CHGNet

            model_dict = loaded.get("model")
            if isinstance(model_dict, Mapping):
                return CHGNet.from_dict(dict(model_dict)).to(device)
            raise ValueError(
                f"Verified CHGNet archive {checkpoint_path} lacks an in-memory 'model' dictionary; "
                "refusing unrestricted secondary from_file reload."
            )
        if arch.startswith("sevennet"):
            from sevenn.util import model_from_checkpoint

            model_obj, _ = model_from_checkpoint(dict(loaded))
            return model_obj.to(device)
        inner = loaded.get("model")
        if isinstance(inner, torch.nn.Module):
            return inner.to(device)
    raise TypeError(
        f"Checkpoint {checkpoint_path} deserialized to {type(loaded).__name__} rather than torch.nn.Module; "
        "specify --architecture chgnet or --architecture sevennet for state-dict archives."
    )


def safe_load_parent_checkpoint(
    checkpoint_path: Path | str,
    *,
    architecture: str | None = None,
    device: str = "cpu",
    allow_trusted_architecture_globals: bool = False,
    allow_uninspected_nested_archive: bool = False,
):
    """Inspect a parent checkpoint statically via `StaticPickle` before deserializing with PyTorch.

    Only checkpoints with `static_status == 'parsed'` have complete top-level opcode and global coverage.
    Archives flagged as `refused_nested_serialization` contain uninspected nested serialized streams and are
    rejected unless `allow_uninspected_nested_archive=True` AND `allow_trusted_architecture_globals=True` are both explicitly set.
    """
    import torch
    from saft.static_checkpoint import Refusal, classify_weights_only_globals, inspect_checkpoint

    rep = inspect_checkpoint(checkpoint_path)
    status = rep.get("static_status")
    fmt = rep.get("format")
    if fmt == "torchscript_zip":
        raise Refusal(f"Refusing to execute TorchScript archive {checkpoint_path}")
    if fmt == "safetensors":
        raise Refusal("Bare safetensors state_dict requires model construction prior to load_file.")
    if status == "refused_nested_serialization" and not allow_uninspected_nested_archive:
        raise Refusal(
            f"Refusing archive {checkpoint_path} with uninspected nested serialization ({rep.get('reason')}); "
            "pass --allow-uninspected-nested-archive together with --allow-trusted-architecture-globals only for verified trusted MACE archives."
        )
    if status not in {"parsed", "refused_nested_serialization"}:
        raise Refusal(f"Refusing to load unparsed checkpoint {checkpoint_path} ({status}): {rep.get('reason')}")
    cls = classify_weights_only_globals(rep.get("pickle_globals", []))
    if status == "parsed" and cls["within_default_allowlist"]:
        loaded = torch.load(str(checkpoint_path), map_location=device, weights_only=True)
        return _instantiate_loaded_parent_model(loaded, checkpoint_path, architecture, device)
    disallowed = [
        g for g in cls["nondefault_globals"]
        if not any(g.startswith(pref) for pref in TRUSTED_ARCHITECTURE_GLOBAL_PREFIXES)
    ]
    if disallowed or not allow_trusted_architecture_globals:
        raise Refusal(
            f"Checkpoint {checkpoint_path} ({status}: {rep.get('reason', 'non-default globals')}) references "
            f"non-default pickle globals {cls['nondefault_globals']}; "
            "pass --allow-trusted-architecture-globals only for verified trusted MACE/CHGNet/SevenNet checkpoints."
        )
    loaded = torch.load(str(checkpoint_path), map_location=device, weights_only=False)
    return _instantiate_loaded_parent_model(loaded, checkpoint_path, architecture, device)



def _evaluate_atoms_energy_forces(model, architecture: str, atoms_list: list, z_to_idx: Mapping[int, int], device: str):
    """Differentiable energy and Cartesian force evaluation across reference or installed MLIP models."""
    import torch

    arch = architecture.lower()
    if hasattr(model, "forward_structures"):
        return model.forward_structures(atoms_list, z_to_idx, device=device)
    if _is_mace_architecture(arch):
        from mace.data import AtomicData, Configuration
        from mace.tools import AtomicNumberTable, torch_geometric

        ztable = AtomicNumberTable([int(z) for z in model.atomic_numbers.tolist()])
        graphs = [
            AtomicData.from_config(
                Configuration(
                    atomic_numbers=at.numbers,
                    positions=at.positions,
                    cell=at.cell.array,
                    pbc=tuple(at.pbc),
                    properties={},
                    property_weights={},
                    head=model.heads[0],
                ),
                z_table=ztable,
                cutoff=float(model.r_max),
                heads=model.heads,
            )
            for at in atoms_list
        ]
        batch = torch_geometric.batch.Batch.from_data_list(graphs).to(device)
        out = model(batch.to_dict(), training=model.training, compute_force=True)
        return out["energy"], out["forces"]
    if arch == "chgnet":
        from pymatgen.core import Structure

        graphs = [
            model.graph_converter(Structure(at.cell.array, at.get_chemical_symbols(), at.positions, coords_are_cartesian=True)).to(device)
            for at in atoms_list
        ]
        out = model(graphs, task="ef")
        counts = torch.tensor([len(at) for at in atoms_list], dtype=torch.float32, device=device)
        energy = out["e"] * counts if getattr(model, "is_intensive", True) else out["e"]
        return energy, torch.cat(out["f"], dim=0)
    if arch.startswith("sevennet"):
        import sevenn._keys as K
        from sevenn.atom_graph_data import AtomGraphData
        from sevenn.train.dataload import unlabeled_atoms_to_graph
        from torch_geometric.data import Batch

        model.set_is_batch_data(True)
        graphs = [AtomGraphData.from_numpy_dict(unlabeled_atoms_to_graph(at, model.cutoff)) for at in atoms_list]
        batch = Batch.from_data_list(graphs).to(device)
        out = model(batch)
        return out[K.PRED_TOTAL_ENERGY].reshape(-1), out[K.PRED_FORCE]
    raise ValueError(f"Unsupported architecture {architecture!r}")


def _build_optimizer_param_groups(
    model,
    *,
    is_mace: bool,
    lr: float,
    eff_wd: float,
    zero_decay_ids: set[int],
    extra_params: list | None = None,
) -> list[dict]:
    """Construct architecture-faithful weight-decay parameter groups (`lambda=0` on MACE `node_embedding`/`skip_tp`/offsets)."""
    decay_params = []
    no_decay_params = []
    seen_ids: set[int] = set()
    for name, param in model.named_parameters():
        if not param.requires_grad or id(param) in seen_ids:
            continue
        seen_ids.add(id(param))
        mace_zero_wd = is_mace and (
            name.startswith(("node_embedding.", "atomic_energies_fn.", "scale_shift."))
            or ".skip_tp." in f".{name}"
            or name.endswith(".bias")
        )
        if id(param) in zero_decay_ids or mace_zero_wd:
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    if extra_params:
        for param in extra_params:
            if param.requires_grad and id(param) not in seen_ids:
                seen_ids.add(id(param))
                decay_params.append(param)
    groups = []
    if decay_params:
        groups.append({"params": decay_params, "lr": lr, "weight_decay": eff_wd})
    if no_decay_params:
        groups.append({"params": no_decay_params, "lr": lr, "weight_decay": 0.0})
    return groups


def _readout_parameter_names(model, architecture: str, is_mace: bool) -> set[str]:
    arch = architecture.lower()
    if is_mace:
        prefixes = ("readouts.", "readout.", "atomic_energies_fn.")
    elif arch == "chgnet":
        prefixes = ("site_wise", "mlp", "composition_model.parametrizations")
    elif arch.startswith("mattersim"):
        prefixes = ("final.", "normalizer.parametrizations")
    else:
        prefixes = ("reduce_", "readout_", "rescale_atomic_energy.parametrizations")
    return {name for name, _ in model.named_parameters() if name.startswith(prefixes)}


def _inject_frozen_base_lora(model, architecture: str, rank: int = 4) -> list[str]:
    """Freeze base parameters and attach rank-4 `MatrixLoRA` / `PathLoRA` adapters to non-species layers."""
    import torch
    from torch.nn.utils import parametrize
    from saft.anchoring import MatrixLoRA, PathLoRA

    for p in model.parameters():
        p.requires_grad_(False)
    o3 = None
    if _is_mace_architecture(architecture) or architecture.lower().startswith("sevennet"):
        import pickle

        try:
            with torch.serialization.safe_globals([slice]):
                from e3nn import o3 as _o3
            o3 = _o3
        except (ImportError, pickle.UnpicklingError, RuntimeError, AttributeError):
            o3 = None
    skip_prefixes = (
        "node_embedding",
        "products",
        "atomic_energies_fn",
        "scale_shift",
        "atom_embedding",
        "composition_model",
        "onehot_to_feature_x",
        "rescale_atomic_energy",
        "normalizer",
    )
    adapted = []
    for name, module in list(model.named_modules()):
        if not name or name.startswith(skip_prefixes) or ".skip_tp" in f".{name}":
            continue
        if isinstance(module, torch.nn.Linear):
            transform = MatrixLoRA(module.weight, rank=rank)
        elif o3 is not None and isinstance(module, o3.Linear) and getattr(module, "internal_weights", False) and module.weight.numel():
            transform = PathLoRA(module, rank=rank)
        elif (
            hasattr(module, "instructions")
            and hasattr(module, "weight_view_for_instruction")
            and getattr(module, "internal_weights", True)
            and getattr(module, "weight", None) is not None
            and module.weight.numel() > 0
            and all(
                not getattr(ins, "has_weight", True) or len(getattr(ins, "path_shape", (0, 0))) == 2
                for ins in module.instructions
            )
        ):
            try:
                transform = PathLoRA(module, rank=rank)
            except ValueError:
                continue
        else:
            continue
        parametrize.register_parametrization(module, "weight", transform)
        adapted.append(name)
    if not adapted:
        raise ValueError("No eligible linear or equivariant modules found for LoRA adaptation.")
    return adapted


def _build_shared_trunk_replay_model(model, architecture: str, is_mace: bool):
    """Build a second readout head sharing all trunk modules with `model` for 1:1 two-head DFT replay."""
    arch = architecture.lower()
    other = copy.deepcopy(model)
    if is_mace:
        head_modules = {"readouts", "readout", "atomic_energies_fn"}
    elif arch == "chgnet":
        head_modules = {"mlp", "composition_model"}
    elif arch.startswith("mattersim"):
        head_modules = {"final", "normalizer"}
    else:
        head_modules = {"reduce_input_to_hidden", "reduce_hidden_to_energy", "rescale_atomic_energy"}
    for mod_key in list(other._modules.keys()):
        if mod_key not in head_modules and mod_key in model._modules:
            other._modules[mod_key] = model._modules[mod_key]
    primary_ids = {id(p) for p in model.parameters()}
    extra_params = [p for p in other.parameters() if id(p) not in primary_ids and p.requires_grad]
    if not extra_params:
        raise ValueError(f"Could not isolate independent replay readout parameters for architecture {architecture!r}")
    return other, extra_params


def run_end_to_end_saft_training(
    model,
    architecture: str,
    training_structures: list,
    supported_atomic_numbers: Iterable[int] | None = None,
    *,
    z_to_row: Mapping[int, int] | None = None,
    replay_structures: list | None = None,
    method: str = "saft_anchor",
    epochs: int = 5,
    batch_size: int = 8,
    lr: float = 1e-4,
    weight_decay: float = 5e-7,
    amsgrad: bool | None = None,
    lambda_force: float = 1.0,
    l2sp_alpha: float = 1e-4,
    lora_rank: int = 4,
    warmup_epochs: int = 3,
    nullspace_coverage: float = 0.95,
    probe_count: int = DEFAULT_PROBE_COUNT,
    force_weight: float = FORCE_LOSS_WEIGHT,
    energy_weight: float = ENERGY_LOSS_WEIGHT,
    seed: int = 0,
    device: str = "cpu",
    energy_key: str = "REF_energy",
    forces_key: str = "REF_forces",
) -> dict:
    """Train a parent potential end-to-end under SAFT or any controlled benchmark baseline."""
    import torch
    from torch.nn.utils import parametrize
    from saft.anchoring import (
        PresentDelta,
        PresentResidual,
        fit_active_reference_offsets,
        force_consistency,
        generate_probes,
        l2sp_penalty,
        set_readout_warmup,
    )
    from saft.architectures import (
        EquivariantNullspaceProjection,
        build_saft_locker,
        extract_species_row_map,
        nonmace_species_views,
    )

    if method not in SUPPORTED_METHODS:
        raise ValueError(f"Unsupported method {method!r}; expected one of {SUPPORTED_METHODS}")

    torch.manual_seed(seed)
    np.random.seed(seed)
    model = model.float().to(device)
    is_mace = _is_mace_architecture(architecture)
    use_amsgrad = is_mace if amsgrad is None else bool(amsgrad)

    if z_to_row is not None:
        row_map = {int(z): int(r) for z, r in z_to_row.items()}
    else:
        try:
            row_map = extract_species_row_map(model, architecture)
        except (AttributeError, ValueError):
            if supported_atomic_numbers is None:
                raise
            row_map = {int(z): i for i, z in enumerate(supported_atomic_numbers)}

    active_z = sorted({int(z) for at in training_structures for z in at.numbers})
    if not active_z or not set(active_z) <= set(row_map):
        raise ValueError("Active training species must be a nonempty subset of the model species row map.")
    seen_indices = [row_map[z] for z in active_z]
    absent_z = sorted(set(row_map) - set(active_z))
    absent_indices = [row_map[z] for z in absent_z]

    eff_lambda_force = _LAMBDA_FORCE_BY_METHOD.get(method, float(lambda_force))
    if method in {"saft_noprobe", "saft_ns"}:
        eff_lambda_force = 0.0
    eff_l2sp_alpha = _L2SP_METHOD_ALPHA.get(method, float(l2sp_alpha))
    is_l2sp = method == "l2sp" or method in _L2SP_METHOD_ALPHA
    is_adamw = method == "adamw" or method in _ADAMW_DECAY_BY_METHOD
    is_warmup = method == "lpft" or method.startswith("lpft_anchor")
    anchored = method.startswith("saft_") or method.startswith("lpft_anchor")
    use_probes = (
        method in {"saft_anchor", "saft_anchor_l005", "saft_anchor_l02", "saft_anchor_l1", "saft_selected",
                   "lpft_anchor", "lpft_anchor_l005", "lpft_anchor_l02", "lpft_anchor_l1"}
        and eff_lambda_force > 0.0
        and probe_count > 0
    )
    need_probe_geometries = use_probes or method == "saft_ns"

    teacher = copy.deepcopy(model).eval() if use_probes else None
    if teacher is not None:
        for p in teacher.parameters():
            p.requires_grad_(False)

    init_params = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad} if is_l2sp else None

    lora_adapted_layers: list[str] = []
    if method == "lora":
        lora_adapted_layers = _inject_frozen_base_lora(model, architecture, rank=lora_rank)

    # Reference-energy protocol:
    # 1. MACE anchored (`saft_*`, `lpft_anchor*`): absent E0 fixed at parent; active PresentResidual.delta zero-initialized.
    # 2. MACE `lpft`: active least-squares E0 refit + absent E0 zeroed, wrapped in trainable PresentResidual.
    # 3. MACE unanchored baselines (`naive`, `wd0`, `l2sp*`, `adamw*`, `lora`): active least-squares E0 refit + absent E0 zeroed.
    # 4. CHGNet / SevenNet-0 (`saft_*`, `lpft*`): PresentDelta least-squares active offset over parent reference vector;
    #    unanchored baselines (`coupled`, `wd0`, `l2sp*`) retain parent reference vector unchanged.
    zero_decay_param_ids: set[int] = set()
    parent_e0_absent_snap = None
    nonmace_ref_absent_snap = None
    nonmace_ref_getter = None
    e0_fit_rank = None

    if is_mace and energy_weight > 0.0 and hasattr(model, "atomic_energies_fn") and hasattr(model.atomic_energies_fn, "atomic_energies"):
        parent_e0 = model.atomic_energies_fn.atomic_energies
        if anchored:
            locker = build_saft_locker(model, architecture, absent_indices, include_references=True)
            parent_e0_absent_snap = parent_e0.detach().reshape(-1).index_select(
                0, torch.tensor(absent_indices, dtype=torch.long, device=device)
            ).clone()
            model.atomic_energies_fn = PresentResidual(parent_e0, seen_indices).to(device)
            zero_decay_param_ids.add(id(model.atomic_energies_fn.delta))
        elif method == "lpft":
            locker = None
            fit = fit_active_reference_offsets(training_structures, row_map, parent_e0, anchored=False, energy_key=energy_key)
            e0_fit_rank = fit["rank"]
            refit_t = torch.as_tensor(fit["full_reference_vector"], dtype=parent_e0.dtype, device=device).reshape_as(parent_e0)
            model.atomic_energies_fn = PresentResidual(refit_t, seen_indices).to(device)
            zero_decay_param_ids.add(id(model.atomic_energies_fn.delta))
        elif method != "replay":
            locker = None
            fit = fit_active_reference_offsets(training_structures, row_map, parent_e0, anchored=False, energy_key=energy_key)
            e0_fit_rank = fit["rank"]
            with torch.no_grad():
                parent_e0.copy_(torch.as_tensor(fit["full_reference_vector"], dtype=parent_e0.dtype, device=device).reshape_as(parent_e0))
        else:
            locker = None
            fit = fit_active_reference_offsets(training_structures, row_map, parent_e0, anchored=False, energy_key=energy_key)
            e0_fit_rank = fit["rank"]
    elif is_mace:
        locker = build_saft_locker(model, architecture, absent_indices, include_references=True) if anchored else None
    else:
        has_present_delta = False
        if (anchored or method == "lpft") and energy_weight > 0.0:
            refs = [x for x in nonmace_species_views(model, architecture, include_references=True) if x[3] == "reference_energy"]
            if len(refs) == 1:
                ref_key, ref_view, ref_axis, _ = refs[0]
                mod_name, param_name = ref_key.rsplit(".", 1)
                ref_mod = model.get_submodule(mod_name)
                if param_name not in dict(ref_mod.named_parameters(recurse=False)) and param_name in dict(ref_mod.named_buffers(recurse=False)):
                    buf_val = getattr(ref_mod, param_name).detach().clone()
                    del ref_mod._buffers[param_name]
                    ref_mod.register_parameter(param_name, torch.nn.Parameter(buf_val, requires_grad=False))
                    ref_view = getattr(ref_mod, param_name)
                elif param_name in dict(ref_mod.named_parameters(recurse=False)):
                    getattr(ref_mod, param_name).requires_grad_(False)
                    ref_view = getattr(ref_mod, param_name)
                orig_1d = ref_view.reshape(-1)
                nonmace_ref_absent_snap = orig_1d.detach().index_select(
                    0, torch.tensor(absent_indices, dtype=torch.long, device=device)
                ).clone()
                fit = fit_active_reference_offsets(training_structures, row_map, orig_1d, anchored=True, energy_key=energy_key)
                e0_fit_rank = fit["rank"]
                delta_mod = PresentDelta(ref_view, seen_indices, ref_axis, fit["delta_active"]).to(device)
                parametrize.register_parametrization(ref_mod, param_name, delta_mod)
                zero_decay_param_ids.add(id(delta_mod.delta))
                has_present_delta = True
                nonmace_ref_getter = lambda m=ref_mod, pn=param_name: getattr(m, pn).reshape(-1)
        locker = (
            build_saft_locker(
                model,
                architecture,
                absent_indices,
                include_references=True,
                exclude_parametrized_reference=has_present_delta,
            )
            if anchored
            else None
        )

    replay_model = None
    replay_extra_params: list = []
    if method == "replay":
        if not replay_structures:
            raise ValueError("replay_structures (--replay-extxyz) is required when method='replay'")
        replay_model, replay_extra_params = _build_shared_trunk_replay_model(model, architecture, is_mace)
        if is_mace and energy_weight > 0.0 and hasattr(model, "atomic_energies_fn") and hasattr(model.atomic_energies_fn, "atomic_energies"):
            fit = fit_active_reference_offsets(training_structures, row_map, model.atomic_energies_fn.atomic_energies, anchored=False, energy_key=energy_key)
            with torch.no_grad():
                model.atomic_energies_fn.atomic_energies.copy_(
                    torch.as_tensor(fit["full_reference_vector"], dtype=model.atomic_energies_fn.atomic_energies.dtype, device=device).reshape_as(
                        model.atomic_energies_fn.atomic_energies
                    )
                )

    probes, probe_meta, teacher_probe_forces = [], [], []
    projector = None
    if need_probe_geometries:
        probes, probe_meta = generate_probes(training_structures, absent_z, seed=seed, count=probe_count)
        if method == "saft_ns":
            projector = EquivariantNullspaceProjection(model, architecture)
            model.eval()
        for start in range(0, len(probes), batch_size):
            grp = probes[start : start + batch_size]
            if projector is not None:
                _evaluate_atoms_energy_forces(model, architecture, grp, row_map, device)
            elif teacher is not None:
                _, f_t = _evaluate_atoms_energy_forces(teacher, architecture, grp, row_map, device)
                sizes = [len(at) for at in grp]
                teacher_probe_forces.extend(t.detach().clone() for t in torch.split(f_t.detach(), sizes, dim=0))
        if projector is not None:
            projector.finish(coverage=nullspace_coverage)
        if teacher is not None:
            del teacher

    base_trainable_names = {n for n, p in model.named_parameters() if p.requires_grad}
    readout_names = _readout_parameter_names(model, architecture, is_mace)

    eff_wd = 0.0 if method == "wd0" else _ADAMW_DECAY_BY_METHOD.get(method, float(weight_decay))
    param_groups = _build_optimizer_param_groups(
        model,
        is_mace=is_mace,
        lr=lr,
        eff_wd=eff_wd,
        zero_decay_ids=zero_decay_param_ids,
        extra_params=replay_extra_params,
    )
    opt_cls = torch.optim.AdamW if is_adamw else torch.optim.Adam
    optimizer = opt_cls(param_groups, lr=lr, amsgrad=use_amsgrad, foreach=False)

    rng = np.random.default_rng(seed)
    epoch_losses: list[float] = []
    for ep in range(1, epochs + 1):
        model.train()
        if is_warmup:
            if ep <= warmup_epochs and readout_names:
                set_readout_warmup(model, readout_names, epoch=ep, warmup_epochs=warmup_epochs)
            for name, param in model.named_parameters():
                if name not in base_trainable_names:
                    param.requires_grad_(False)
                elif ep > warmup_epochs:
                    param.requires_grad_(True)

        order = np.random.default_rng(np.random.SeedSequence([seed, ep])).permutation(len(training_structures))
        batch_losses: list[float] = []
        for step_idx, offset in enumerate(range(0, len(order), batch_size)):
            batch_ids = order[offset : offset + batch_size].tolist()
            batch_atoms = [training_structures[i] for i in batch_ids]
            ref_e = (
                torch.tensor([float(at.info[energy_key]) for at in batch_atoms], dtype=torch.float32, device=device)
                if energy_weight > 0.0
                else None
            )
            ref_f = torch.tensor(
                np.concatenate([np.asarray(at.arrays[forces_key], dtype=np.float32) for at in batch_atoms], axis=0),
                dtype=torch.float32,
                device=device,
            )
            counts = torch.tensor([len(at) for at in batch_atoms], dtype=torch.float32, device=device)

            optimizer.zero_grad(set_to_none=True)
            pred_e, pred_f = _evaluate_atoms_energy_forces(model, architecture, batch_atoms, row_map, device)

            if replay_model is not None and replay_structures:
                rep_rng = np.random.default_rng(np.random.SeedSequence([seed, ep, step_idx, 1777]))
                rep_ids = rep_rng.integers(0, len(replay_structures), size=len(batch_ids)).tolist()
                rep_atoms = [replay_structures[i] for i in rep_ids]
                rep_ref_e = (
                    torch.tensor([float(at.info[energy_key]) for at in rep_atoms], dtype=torch.float32, device=device)
                    if energy_weight > 0.0
                    else None
                )
                rep_ref_f = torch.tensor(
                    np.concatenate([np.asarray(at.arrays[forces_key], dtype=np.float32) for at in rep_atoms], axis=0),
                    dtype=torch.float32,
                    device=device,
                )
                rep_counts = torch.tensor([len(at) for at in rep_atoms], dtype=torch.float32, device=device)
                replay_model.train()
                rep_pred_e, rep_pred_f = _evaluate_atoms_energy_forces(replay_model, architecture, rep_atoms, row_map, device)
                n_tot_comp = float(pred_f.numel() + rep_pred_f.numel())
                loss_f = ((pred_f - ref_f).square().sum() + (rep_pred_f - rep_ref_f).square().sum()) / n_tot_comp
                loss_e = (
                    0.5
                    * (
                        ((pred_e.reshape(-1) - ref_e) / counts).square().mean()
                        + ((rep_pred_e.reshape(-1) - rep_ref_e) / rep_counts).square().mean()
                    )
                    if (ref_e is not None and rep_ref_e is not None)
                    else torch.zeros((), dtype=pred_f.dtype, device=device)
                )
            else:
                loss_f = (pred_f - ref_f).square().mean()
                loss_e = (
                    ((pred_e.reshape(-1) - ref_e) / counts).square().mean()
                    if ref_e is not None
                    else torch.zeros((), dtype=pred_f.dtype, device=device)
                )

            total_loss = float(force_weight) * loss_f + (float(energy_weight) * loss_e if energy_weight > 0.0 else 0.0)

            if use_probes:
                # MACE draws 1:1 with the current target batch; CHGNet and SevenNet-0 draw fixed `batch_size` (8) probes/step.
                n_step_probes = len(batch_ids) if is_mace else int(batch_size)
                if is_mace:
                    p_ids = rng.integers(0, len(probes), size=n_step_probes).tolist()
                else:
                    step_rng = np.random.default_rng(np.random.SeedSequence([seed, ep, step_idx, 991]))
                    p_ids = step_rng.integers(0, len(probes), size=n_step_probes).tolist()
                p_atoms = [probes[i] for i in p_ids]
                _, student_pf = _evaluate_atoms_energy_forces(model, architecture, p_atoms, row_map, device)
                target_pf = torch.cat([teacher_probe_forces[i] for i in p_ids], dim=0).to(student_pf)
                total_loss = total_loss + float(eff_lambda_force) * force_consistency(student_pf, target_pf)
            elif is_l2sp and init_params is not None:
                total_loss = total_loss + l2sp_penalty(model, init_params, eff_l2sp_alpha)

            before_proj = projector.before_step() if projector is not None else None
            total_loss.backward()
            optimizer.step()
            if projector is not None and before_proj is not None:
                projector.after_step(before_proj)
            if locker is not None:
                locker.after_step(optimizer)
            batch_losses.append(float(total_loss.detach().cpu()))
        epoch_losses.append(sum(batch_losses) / max(1, len(batch_losses)))

    unequal_absent_scalars = 0
    checked_absent_scalars = 0
    if locker is not None:
        for view, _param, idx_t, snap, _flags in locker.entries:
            cur = view.detach().index_select(0, idx_t)
            checked_absent_scalars += int(cur.numel())
            unequal_absent_scalars += int((cur.contiguous().view(torch.int32) != snap.contiguous().view(torch.int32)).sum().item())
    if parent_e0_absent_snap is not None and hasattr(model.atomic_energies_fn, "effective"):
        eff_abs = model.atomic_energies_fn.effective().detach().reshape(-1).index_select(
            0, torch.tensor(absent_indices, dtype=torch.long, device=device)
        )
        unequal_absent_scalars += int((eff_abs.contiguous().view(torch.int32) != parent_e0_absent_snap.contiguous().view(torch.int32)).sum().item())
    if nonmace_ref_absent_snap is not None and nonmace_ref_getter is not None:
        cur_ref_abs = nonmace_ref_getter().detach().index_select(
            0, torch.tensor(absent_indices, dtype=torch.long, device=device)
        )
        checked_absent_scalars += int(cur_ref_abs.numel())
        unequal_absent_scalars += int((cur_ref_abs.contiguous().view(torch.int32) != nonmace_ref_absent_snap.contiguous().view(torch.int32)).sum().item())

    return {
        "architecture": architecture,
        "method": method,
        "optimizer": "adamw" if is_adamw else "adam",
        "amsgrad": use_amsgrad,
        "epochs": epochs,
        "active_atomic_numbers": active_z,
        "absent_atomic_numbers": absent_z,
        "active_row_indices": seen_indices,
        "absent_row_indices": absent_indices,
        "e0_fit_rank": e0_fit_rank,
        "lora_adapted_layers": lora_adapted_layers,
        "probe_count": len(probes),
        "probe_records_sample": probe_meta[:3],
        "weight_decay": eff_wd,
        "present_offset_weight_decay": 0.0 if zero_decay_param_ids else None,
        "force_weight": force_weight,
        "energy_weight": energy_weight,
        "lambda_force": eff_lambda_force if use_probes else 0.0,
        "epoch_losses": epoch_losses,
        "checked_absent_scalars": checked_absent_scalars,
        "bitwise_unequal_absent_scalars": unequal_absent_scalars,
    }


def build_demo_mace_like_potential(
    supported_z: tuple[int, ...] = (1, 3, 6, 8, 11, 17, 25, 27, 28, 35),
    *,
    seed: int | None = None,
):
    """Construct a self-contained differentiable 16-view MACE-topology potential on CPU for end-to-end SAFT verification."""
    from types import SimpleNamespace
    import torch

    if seed is not None:
        torch.manual_seed(seed)

    class _AtomicE0(torch.nn.Module):
        def __init__(self, n_species: int) -> None:
            super().__init__()
            self.atomic_energies = torch.nn.Parameter(torch.linspace(-4.5, -1.2, n_species, dtype=torch.float32))

        def forward(self, one_hot: torch.Tensor) -> torch.Tensor:
            return one_hot @ torch.atleast_2d(self.atomic_energies).T.to(one_hot)

    class _Contraction(torch.nn.Module):
        def __init__(self, n_species: int, n_chan: int) -> None:
            super().__init__()
            self.weights_max = torch.nn.Parameter(torch.randn(n_species, 2, n_chan, dtype=torch.float32) * 0.08)
            self.weights = torch.nn.ParameterList([
                torch.nn.Parameter(torch.randn(n_species, 2, n_chan, dtype=torch.float32) * 0.08),
                torch.nn.Parameter(torch.randn(n_species, 2, n_chan, dtype=torch.float32) * 0.08),
            ])

    class _ProductBlock(torch.nn.Module):
        def __init__(self, n_species: int, n_chan: int, n_contr: int) -> None:
            super().__init__()
            self.symmetric_contractions = torch.nn.Module()
            self.symmetric_contractions.contractions = torch.nn.ModuleList(
                [_Contraction(n_species, n_chan) for _ in range(n_contr)]
            )

    class _LinearWrap(torch.nn.Module):
        def __init__(self, n_species: int, n_chan: int) -> None:
            super().__init__()
            self.linear = torch.nn.Module()
            self.linear.irreps_in = SimpleNamespace(num_irreps=n_species)
            self.linear.weight = torch.nn.Parameter(torch.randn(n_species * n_chan, dtype=torch.float32) * 0.1)

    class _SkipTP(torch.nn.Module):
        def __init__(self, n_species: int, n_chan: int, n_paths: int) -> None:
            super().__init__()
            self.n_species = n_species
            self.n_chan = n_chan
            self.n_paths = n_paths
            self.irreps_in2 = SimpleNamespace(dim=n_species)
            self.weight = torch.nn.Parameter(torch.randn(n_paths * n_chan * n_species * n_chan, dtype=torch.float32) * 0.05)

        def weight_views(self):
            chunk = self.n_chan * self.n_species * self.n_chan
            for p in range(self.n_paths):
                yield self.weight.narrow(0, p * chunk, chunk).view(self.n_chan, self.n_species, self.n_chan)

    class _SkipWrap(torch.nn.Module):
        def __init__(self, n_species: int, n_chan: int, n_paths: int) -> None:
            super().__init__()
            self.skip_tp = _SkipTP(n_species, n_chan, n_paths)

    class _DemoMACEPotential(torch.nn.Module):
        def __init__(self, z_tuple: tuple[int, ...], n_chan: int = 8) -> None:
            super().__init__()
            s = len(z_tuple)
            self.supported_z = z_tuple
            self.n_chan = n_chan
            self.register_buffer("atomic_numbers", torch.tensor(z_tuple, dtype=torch.long))
            self.node_embedding = _LinearWrap(s, n_chan)
            self.products = torch.nn.ModuleList([_ProductBlock(s, n_chan, 2), _ProductBlock(s, n_chan, 1)])
            self.interactions = torch.nn.ModuleList([_SkipWrap(s, n_chan, 1), _SkipWrap(s, n_chan, 4)])
            self.shared_mixer = torch.nn.Linear(n_chan, n_chan, bias=False)
            self.readout = torch.nn.Linear(n_chan, 1, bias=False)
            self.atomic_energies_fn = _AtomicE0(s)
            self.scale_shift = torch.nn.Module()
            self.scale_shift.register_buffer("scale", torch.tensor(1.0, dtype=torch.float32))
            self.scale_shift.register_buffer("shift", torch.tensor(0.0, dtype=torch.float32))

        def forward_structures(self, atoms_list: list, z_to_idx: Mapping[int, int], device: str = "cpu"):
            s = len(self.supported_z)
            c = self.n_chan
            emb_table = self.node_embedding.linear.weight.view(s, c)
            p0_w = self.products[0].symmetric_contractions.contractions[0].weights_max[:, 0, :]
            skip0 = next(self.interactions[0].skip_tp.weight_views())

            energies = []
            forces = []
            for at in atoms_list:
                pos = torch.tensor(at.positions, dtype=torch.float32, device=device, requires_grad=True)
                sp_idx = torch.tensor([z_to_idx[int(z)] for z in at.numbers], dtype=torch.long, device=device)
                one_hot = torch.nn.functional.one_hot(sp_idx, num_classes=s).to(torch.float32)
                e_ref = self.atomic_energies_fn(one_hot).sum()

                diff = pos.unsqueeze(1) - pos.unsqueeze(0)
                if at.pbc.any():
                    cell = torch.tensor(np.asarray(at.cell.array), dtype=torch.float32, device=device)
                    inv_cell = torch.linalg.inv(cell)
                    frac = diff @ inv_cell
                    frac = frac - torch.round(frac)
                    diff = frac @ cell
                dist2 = (diff * diff).sum(dim=-1) + torch.eye(len(at), device=device) * 1e6
                env = torch.exp(-0.35 * dist2).sum(dim=1, keepdim=True)

                h0 = emb_table.index_select(0, sp_idx) * env
                h_mix = self.shared_mixer(h0) + p0_w.index_select(0, sp_idx) * env
                skip_per_atom = skip0.index_select(1, sp_idx).permute(1, 0, 2)
                skip_term = torch.bmm(h0.unsqueeze(1), skip_per_atom).squeeze(1)
                e_int = self.readout(torch.tanh(h_mix) + 0.1 * skip_term).sum()
                e_tot = e_ref + e_int
                f_at = -torch.autograd.grad(e_tot, pos, create_graph=self.training)[0]
                energies.append(e_tot)
                forces.append(f_at)
            return torch.stack(energies), torch.cat(forces, dim=0)

    return _DemoMACEPotential(supported_z)


def run_demo_training(seed: int = 0, epochs: int = 4, probe_count: int = 32) -> dict:
    """Execute a self-contained end-to-end SAFT crystal fine-tuning run on CPU."""
    import random
    import torch
    from ase.build import bulk

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    supported_z = (1, 3, 6, 8, 11, 17, 25, 27, 28, 35)
    rng = np.random.default_rng(seed)
    train_crystals = []
    for k in range(16):
        at = bulk("LiO", "rocksalt", a=4.18) * (2, 2, 2)
        at.numbers[0] = 28  # Ni
        at.numbers[2] = 25  # Mn
        at.numbers[4] = 27  # Co
        at.positions = at.positions + rng.normal(0.0, 0.04, size=at.positions.shape)
        at.info["REF_energy"] = float(-3.4 * len(at) + 0.05 * k)
        at.arrays["REF_forces"] = rng.normal(0.0, 0.12, size=(len(at), 3)).astype(np.float32)
        train_crystals.append(at)

    demo_model = build_demo_mace_like_potential(supported_z, seed=seed)
    return run_end_to_end_saft_training(
        demo_model,
        "mace",
        train_crystals,
        supported_z,
        method="saft_anchor",
        epochs=epochs,
        batch_size=8,
        lr=5e-3,
        weight_decay=5e-7,
        lambda_force=1.0,
        probe_count=probe_count,
        seed=seed,
        device="cpu",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="End-to-end SAFT fine-tuning driver and deterministic 134-inorganic / 32-organic configuration matrix.")
    parser.add_argument("--print-benchmark-grid", action="store_true", help="Print JSON summary of all 134 inorganic and 32 organic run configurations (use --output to dump full 134 + 32 matrix).")
    parser.add_argument("--train-demo", action="store_true", help="Run self-contained end-to-end SAFT fine-tuning on periodic Li-Mn-Co-Ni-O crystals on CPU.")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Optional parent MACE/CHGNet/SevenNet checkpoint path for end-to-end fine-tuning.")
    parser.add_argument("--allow-trusted-architecture-globals", action="store_true", help="Permit top-level StaticPickle-parsed checkpoints referencing trusted MACE/CHGNet/SevenNet classes outside PyTorch's default weights_only=True allowlist (uses legacy weights_only=False).")
    parser.add_argument("--allow-uninspected-nested-archive", action="store_true", help="Explicitly opt into loading nested MACE archives whose inner serialized byte streams are not recursively inspected by StaticPickle (requires --allow-trusted-architecture-globals; never use on untrusted files).")
    parser.add_argument("--architecture", choices=["mace", "chgnet", "sevennet"], default="mace", help="Architecture for --checkpoint fine-tuning.")
    parser.add_argument("--train-extxyz", type=Path, default=None, help="Training structures (.extxyz) with REF_energy and REF_forces labels.")
    parser.add_argument("--replay-extxyz", type=Path, default=None, help="Optional external DFT replay pool (.extxyz) when --method replay is selected.")
    parser.add_argument("--method", choices=list(SUPPORTED_METHODS), default="saft_anchor")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=5e-7)
    parser.add_argument("--l2sp-alpha", type=float, default=1e-4)
    parser.add_argument("--lambda-force", type=float, default=1.0)
    parser.add_argument("--force-weight", type=float, default=FORCE_LOSS_WEIGHT, help="Cartesian force MSE weight w_F (default 100.0).")
    parser.add_argument("--energy-weight", type=float, default=ENERGY_LOSS_WEIGHT, help="Per-atom energy MSE weight w_E (set 0.0 for force-only liquid water fine-tuning).")
    parser.add_argument("--probe-count", type=int, default=DEFAULT_PROBE_COUNT)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--output-safetensors", type=Path, default=None, help="Optional path to export canonical fine-tuned state_dict as safetensors.")
    parser.add_argument("--output", type=Path, default=None, help="Optional output JSON path for the full configuration grid or training receipt.")
    args = parser.parse_args()

    if args.train_demo:
        receipt = run_demo_training(seed=args.seed, epochs=min(args.epochs, 6), probe_count=min(args.probe_count, 32))
        if args.output is not None:
            args.output.write_bytes((json.dumps(receipt, indent=2) + "\n").encode("utf-8"))
        print(json.dumps(receipt, indent=2))
        return

    if args.checkpoint is not None:
        if args.train_extxyz is None:
            raise ValueError("--train-extxyz is required when --checkpoint is provided.")
        from ase.io import read
        from saft.anchoring import export_canonical_state_dict
        from saft.architectures import extract_species_row_map

        structures = read(str(args.train_extxyz), index=":")
        replay_structures = read(str(args.replay_extxyz), index=":") if args.replay_extxyz is not None else None
        model = safe_load_parent_checkpoint(
            args.checkpoint,
            architecture=args.architecture,
            device=args.device,
            allow_trusted_architecture_globals=args.allow_trusted_architecture_globals,
            allow_uninspected_nested_archive=args.allow_uninspected_nested_archive,
        )
        row_map = extract_species_row_map(model, args.architecture)
        receipt = run_end_to_end_saft_training(
            model,
            args.architecture,
            structures,
            z_to_row=row_map,
            replay_structures=replay_structures,
            method=args.method,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            l2sp_alpha=args.l2sp_alpha,
            lambda_force=args.lambda_force,
            force_weight=args.force_weight,
            energy_weight=args.energy_weight,
            probe_count=args.probe_count,
            seed=args.seed,
            device=args.device,
        )
        if args.output_safetensors is not None:
            from safetensors.torch import save_file

            canonical_state = export_canonical_state_dict(model)
            save_file(canonical_state, str(args.output_safetensors))
            receipt["output_safetensors"] = str(args.output_safetensors)
        if args.output is not None:
            args.output.write_bytes((json.dumps(receipt, indent=2) + "\n").encode("utf-8"))
        print(json.dumps(receipt, indent=2))
        return

    grid = build_benchmark_run_grid()
    summary = {
        "inorganic_run_count": len(grid["inorganic_134_runs"]),
        "organic_run_count": len(grid["organic_32_runs"]),
        "water_snapshot_count": len(grid["water_20_snapshots"]),
        "three_factor_ablation_control_count": len(grid["three_factor_ablation_controls"]),
        "inorganic_active_atomic_numbers": list(INORGANIC_ACTIVE_ELEMENTS),
        "organic_active_atomic_numbers": list(ORGANIC_ACTIVE_ELEMENTS),
        "water_active_atomic_numbers": list(WATER_ACTIVE_ELEMENTS),
        "force_loss_weight": FORCE_LOSS_WEIGHT,
        "energy_loss_weight": ENERGY_LOSS_WEIGHT,
        "default_probe_count": DEFAULT_PROBE_COUNT,
        "supported_methods": list(SUPPORTED_METHODS),
        "exported_primitives": [
            "build_saft_locker",
            "extract_species_row_map",
            "PresentResidual",
            "PresentDelta",
            "fit_active_reference_offsets",
            "export_canonical_state_dict",
            "generate_probes",
            "set_readout_warmup",
            "EquivariantNullspaceProjection",
            "run_end_to_end_saft_training",
        ],
    }
    if args.output is not None:
        args.output.write_bytes((json.dumps({**summary, **grid}, indent=2) + "\n").encode("utf-8"))
    if args.print_benchmark_grid or args.output is None:
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
