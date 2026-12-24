"""Topology-checked species-indexed parameter views and equivariant projection hooks for MACE, CHGNet, SevenNet, and MatterSim."""
from __future__ import annotations

import pickle
import re
from typing import Iterator
import torch

from .anchoring import FrozenSpecies, IrrepCovariance, SliceView, nullspace_gradient


def mace_species_views(model: torch.nn.Module, include_e0: bool = True) -> Iterator[SliceView]:
    """Yield all 16 element-indexed views (`node_embedding`, 9 `SymmetricContraction` weights, 5 `skip_tp` paths, and `atomic_energies_fn.atomic_energies`) in MACE."""
    zs = model.atomic_numbers.tolist()
    n = len(zs)
    params = dict(model.named_parameters())
    buffers = dict(model.named_buffers())
    key = "node_embedding.linear.weight"
    if model.node_embedding.linear.irreps_in.num_irreps != n:
        raise ValueError("MACE node_embedding input multiplicity differs from atomic_numbers length.")
    yield SliceView(key, params[key].view(n, -1), params[key])
    for k, p in params.items():
        if re.fullmatch(r"products\.\d+\.symmetric_contractions\.contractions\.\d+\.(?:weights_max|weights\.\d+)", k):
            if p.shape[0] != n:
                raise ValueError(f"Unexpected MACE contraction species axis on {k}: {tuple(p.shape)}")
            yield SliceView(k, p, p)
    for i, block in enumerate(model.interactions):
        tp = block.skip_tp
        key = f"interactions.{i}.skip_tp.weight"
        if key not in params:
            continue
        pieces = list(tp.weight_views())
        if sum(v.numel() for v in pieces) != params[key].numel():
            raise ValueError(f"Incomplete skip_tp weight view layout on {key}")
        for j, v in enumerate(pieces):
            if v.ndim != 3 or v.shape[1] != n or tp.irreps_in2.dim != n:
                raise ValueError(f"Unsupported skip_tp self-connection species axis on {key}:path{j}")
            yield SliceView(f"{key}:path{j}", v.transpose(0, 1), params[key])
    if include_e0:
        e0_key = "atomic_energies_fn.atomic_energies"
        e0_t = params.get(e0_key, buffers.get(e0_key))
        if e0_t is None:
            raise ValueError("MACE atomic_energies_fn.atomic_energies missing from model state.")
        if e0_t.numel() != n:
            raise ValueError(f"MACE atomic_energies length {e0_t.numel()} != {n}")
        yield SliceView(e0_key, e0_t.view(n, -1), e0_t)


def mace_invariant_views_18(model: torch.nn.Module) -> dict[str, list]:
    """Return the 16 absent-species views plus the 2 global `scale_shift` buffers forming MACE's 18-entry slice-identity check."""
    species = list(mace_species_views(model, include_e0=True))
    if len(species) != 16:
        raise ValueError(f"Expected 16 MACE species views, found {len(species)}")
    state = dict(model.named_parameters())
    state.update(dict(model.named_buffers()))
    globals_2 = []
    for gk in ("scale_shift.scale", "scale_shift.shift"):
        if gk not in state or state[gk].numel() != 1:
            raise ValueError(f"Required MACE global scalar {gk} missing or non-scalar.")
        globals_2.append((gk, state[gk]))
    return {"species_views": species, "global_scalars": globals_2}


def mace_force_bearing_species_views(model: torch.nn.Module) -> Iterator[SliceView]:
    """Yield the 15 force-bearing MACE species views (`node_embedding`, 9 `SymmetricContraction` weights, and 5 `skip_tp` paths; excludes `E_0`, whose fixed-composition Cartesian force gradient vanishes identically)."""
    return mace_species_views(model, include_e0=False)


@torch.no_grad()
def mace_transplant_slices(
    receiver: torch.nn.Module,
    donor: torch.nn.Module,
    absent_indices,
    *,
    include_e0: bool = True,
) -> torch.nn.Module:
    """Copy absent species parameter slices (`15` force-bearing views when `include_e0=False`, as in fixed-composition force-RMSE transplantation, or all `16` views including `atomic_energies_fn.atomic_energies` when `include_e0=True`) from `donor` into `receiver` bit-identically."""
    if receiver.atomic_numbers.tolist() != donor.atomic_numbers.tolist():
        raise ValueError("Element table order mismatch between receiver and donor.")
    dst = list(mace_species_views(receiver, include_e0=include_e0))
    src = list(mace_species_views(donor, include_e0=include_e0))
    if [v.name for v in dst] != [v.name for v in src]:
        raise ValueError("MACE slice topology mismatch between receiver and donor.")
    for d, s in zip(dst, src):
        idx = torch.as_tensor(absent_indices, dtype=torch.long, device=d.view.device)
        d.view.index_copy_(0, idx, s.view.index_select(0, idx.to(s.view.device)).to(d.view))
    return receiver


def chgnet_species_views(model: torch.nn.Module, include_references: bool = False):
    """Yield explicit semantic element axes for CHGNet."""
    yield "atom_embedding.embedding.weight", model.atom_embedding.embedding.weight, 0, "embedding"
    if include_references and getattr(model, "composition_model", None) is not None:
        yield "composition_model.fc.weight", model.composition_model.fc.weight, 1, "reference_energy"


def mattersim_species_views(model: torch.nn.Module, include_references: bool = False):
    """Yield explicit semantic element axes for MatterSim."""
    yield "atom_embedding.mlp.0.linear.weight", model.atom_embedding.mlp[0].linear.weight, 1, "embedding"
    if include_references:
        for key in ("shift", "scale"):
            val = getattr(model.normalizer, key, None)
            if val is not None:
                yield f"normalizer.{key}", val, 0, ("reference_energy" if key == "shift" else "species_scale")


def sevennet_species_views(model: torch.nn.Module, include_references: bool = False):
    """Yield explicit semantic element axes (`onehot_to_feature_x` and `SelfConnectionIntro`) for SevenNet."""
    linear = model._modules["onehot_to_feature_x"].linear
    for i, instruction in enumerate(linear.instructions):
        if instruction.i_in == 0:
            yield f"onehot_to_feature_x.linear.weight/instruction{i}", linear.weight_view_for_instruction(i), 0, "embedding"
    for name, module in model.named_modules():
        if module.__class__.__name__ == "SelfConnectionIntro" and hasattr(module, "fc_tensor_product"):
            tp = module.fc_tensor_product
            for i, instruction in enumerate(tp.instructions):
                if getattr(instruction, "has_weight", True):
                    yield f"{name}.fc_tensor_product.weight/instruction{i}", tp.weight_view_for_instruction(i), 1, "species_self_connection"
    if include_references and "rescale_atomic_energy" in model._modules:
        scaler = model._modules["rescale_atomic_energy"]
        yield "rescale_atomic_energy.shift", scaler.shift, scaler.shift.ndim - 1, "reference_energy"
        yield "rescale_atomic_energy.scale", scaler.scale, scaler.scale.ndim - 1, "species_scale"


def nonmace_species_views(model: torch.nn.Module, architecture: str, include_references: bool = False):
    """Dispatch explicit semantic element-axis extraction across CHGNet, MatterSim, and SevenNet."""
    arch = architecture.lower()
    if arch == "chgnet":
        yield from chgnet_species_views(model, include_references=include_references)
    elif arch.startswith("mattersim"):
        yield from mattersim_species_views(model, include_references=include_references)
    elif arch.startswith("sevennet"):
        yield from sevennet_species_views(model, include_references=include_references)
    else:
        raise ValueError(f"Unsupported non-MACE architecture {architecture!r}; expected chgnet, mattersim, or sevennet.")


@torch.no_grad()
def nonmace_transplant_slices(
    receiver: torch.nn.Module,
    donor: torch.nn.Module,
    architecture: str,
    absent_indices,
    *,
    include_references: bool = False,
) -> torch.nn.Module:
    """Copy absent species parameter slices from `donor` into `receiver` bit-identically for CHGNet, SevenNet, or MatterSim (equation 3)."""
    dst = list(nonmace_species_views(receiver, architecture, include_references=include_references))
    src = list(nonmace_species_views(donor, architecture, include_references=include_references))
    if [(k, ax, cat) for k, _v, ax, cat in dst] != [(k, ax, cat) for k, _v, ax, cat in src]:
        raise ValueError(f"Non-MACE slice topology mismatch between receiver and donor for {architecture!r}.")
    for (_dk, d_view, d_ax, _dc), (_sk, s_view, s_ax, _sc) in zip(dst, src):
        d_m = d_view.movedim(d_ax, 0)
        s_m = s_view.movedim(s_ax, 0)
        idx = torch.as_tensor(absent_indices, dtype=torch.long, device=d_m.device)
        d_m.index_copy_(0, idx, s_m.index_select(0, idx.to(s_m.device)).to(d_m))
    return receiver


@torch.no_grad()
def chgnet_transplant_slices(
    receiver: torch.nn.Module,
    donor: torch.nn.Module,
    absent_indices,
    *,
    include_references: bool = False,
) -> torch.nn.Module:
    """Copy absent rows of CHGNet's 94-row atom embedding (and optional reference energies) from `donor` into `receiver`."""
    return nonmace_transplant_slices(receiver, donor, "chgnet", absent_indices, include_references=include_references)


@torch.no_grad()
def sevennet_transplant_slices(
    receiver: torch.nn.Module,
    donor: torch.nn.Module,
    absent_indices,
    *,
    include_references: bool = False,
) -> torch.nn.Module:
    """Copy absent rows of SevenNet's species projection views (and optional reference shift/scale) from `donor` into `receiver`."""
    return nonmace_transplant_slices(receiver, donor, "sevennet", absent_indices, include_references=include_references)


def extract_species_row_map(model: torch.nn.Module, architecture: str) -> dict[int, int]:
    """Extract the exact atomic-number-to-row mapping (`Z -> row_index`) without sorting non-monotone type maps."""
    arch = architecture.lower()
    if arch.startswith("mace") or arch in ("mp0b3", "off23", "mpa0"):
        return {int(z): i for i, z in enumerate(model.atomic_numbers.tolist())}
    if arch == "chgnet":
        n_rows = int(model.atom_embedding.embedding.weight.shape[0])
        return {z: z - 1 for z in range(1, n_rows + 1)}
    if arch.startswith("mattersim"):
        max_z = int(getattr(model, "max_z", model.atom_embedding.mlp[0].linear.weight.shape[1] - 1))
        return {z: z for z in range(1, max_z + 1)}
    if arch.startswith("sevennet"):
        raw_map = getattr(model, "type_map", None) or getattr(model, "_type_map", None)
        if not isinstance(raw_map, dict) or not raw_map:
            raise ValueError("SevenNet model must expose a non-empty type_map / _type_map dictionary.")
        return {int(z): int(row) for z, row in raw_map.items() if int(z) > 0}
    raise ValueError(f"Unsupported architecture {architecture!r}")


def build_saft_locker(
    model: torch.nn.Module,
    architecture: str,
    absent_indices,
    *,
    include_references: bool = True,
    exclude_parametrized_reference: bool = False,
) -> FrozenSpecies:
    """Construct a `FrozenSpecies` bitwise slice locker for `mace` (or family aliases `mp0b3`, `off23`, `mpa0`), `chgnet`, `sevennet`, or `mattersim`."""
    arch = architecture.lower()
    if arch.startswith("mace") or arch in ("mp0b3", "off23", "mpa0"):
        return FrozenSpecies(list(mace_species_views(model, include_e0=include_references and not exclude_parametrized_reference)), absent_indices)
    tensors = list(model.parameters()) + list(model.buffers())
    slices = []
    for key, view, axis, category in nonmace_species_views(model, arch, include_references=include_references):
        if exclude_parametrized_reference and category == "reference_energy":
            continue
        matches = [p for p in tensors if p.untyped_storage().data_ptr() == view.untyped_storage().data_ptr()]
        if len(matches) != 1:
            raise ValueError(f"Cannot uniquely bind backing tensor storage for slice view {key}")
        slices.append(SliceView(key, view.movedim(axis, 0), matches[0]))
    return FrozenSpecies(slices, absent_indices)


class EquivariantNullspaceProjection:
    """Calibrate probe activation covariance and project shared trunk updates onto the orthogonal complement `I - U U^T`."""
    def __init__(self, model: torch.nn.Module, architecture: str):
        self.layers = {}
        self.hooks = []
        self.projectors = {}
        self.locked = set()
        o3 = None
        arch_l = architecture.lower()
        if arch_l.startswith(("sevennet", "mace")) or arch_l in ("mp0b3", "off23", "mpa0"):
            try:
                with torch.serialization.safe_globals([slice]):
                    from e3nn import o3 as _o3
                o3 = _o3
                for name, module in model.named_modules():
                    if isinstance(module, o3.TensorProduct) and not module.internal_weights and (
                        name.endswith(".convolution") or "conv_tp" in name
                    ):
                        suffix = ".conv_tp_weights" if "conv_tp" in name else ".weight_nn"
                        self.locked.add(name.rsplit(".", 1)[0] + suffix)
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
        for name, module in model.named_modules():
            if name.startswith(skip_prefixes) or ".skip_tp" in f".{name}" or module.__class__.__name__ == "SelfConnectionIntro":
                continue
            if o3 is not None and isinstance(module, o3.Linear) and module.internal_weights and module.weight.numel():
                spans = [(sl, mul, ir.dim) for sl, (mul, ir) in zip(module.irreps_in.slices(), module.irreps_in)]
                kind = "irrep"
            elif isinstance(module, torch.nn.Linear):
                spans = [(slice(None), module.in_features, 1)]
                kind = "linear"
            elif module.__class__.__name__ == "_Layer" and hasattr(module, "weight") and module.weight.ndim == 2:
                spans = [(slice(None), module.weight.shape[0], 1)]
                kind = "fc"
            else:
                continue
            if not module.weight.requires_grad:
                continue
            self.layers[name] = (module, spans, [IrrepCovariance(m) for _, m, _ in spans], kind)

            def observe(mod, args, n=name):
                _, ss, covs, _ = self.layers[n]
                for (sl, m, d), cov in zip(ss, covs):
                    cov.observe(args[0].detach()[..., sl].reshape(-1, m, d))

            self.hooks.append(module.register_forward_pre_hook(observe))

    def finish(self, coverage: float = 0.95) -> dict:
        for h in self.hooks:
            h.remove()
        self.hooks = []
        records = {}
        for name, (module, spans, covs, kind) in self.layers.items():
            if getattr(module, "bias", None) is not None:
                module.bias.requires_grad_(False)
            if any(c.samples == 0 for c in covs) or any(name == p or name.startswith(p + ".") for p in self.locked):
                module.weight.requires_grad_(False)
                records[name] = {"status": "frozen"}
                continue
            bases = [c.basis(coverage) for c in covs]

            def project(t, m=module, bb=bases, k=kind):
                out = t.detach().clone()
                if k == "irrep":
                    for i, ins in enumerate(m.instructions):
                        if ins.i_in >= 0 and getattr(ins, "has_weight", True):
                            block = m.weight_view_for_instruction(i, out)
                            block.copy_(nullspace_gradient(block, bb[ins.i_in], 0))
                else:
                    out.copy_(nullspace_gradient(out, bb[0], 1 if k == "linear" else 0))
                return out

            module.weight.register_hook(project)
            self.projectors[module.weight] = project
            records[name] = {"kind": kind, "protected_ranks": [b.shape[1] for b in bases]}
        return records

    @torch.no_grad()
    def before_step(self) -> dict:
        return {p: p.detach().clone() for p in self.projectors if p.requires_grad}

    @torch.no_grad()
    def after_step(self, before: dict) -> None:
        for p, initial in before.items():
            p.copy_(initial + self.projectors[p](p - initial))
