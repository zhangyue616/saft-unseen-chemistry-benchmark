"""Single-head species anchoring, training-frame probes, and irrep-channel projection."""
from dataclasses import dataclass
import numpy as np
import torch
from ase.data import covalent_radii
from ase.geometry import get_distances, minkowski_reduce

@dataclass
class SliceView:
    """A parent/child view with the species index on axis 0; must share parameter storage."""
    name: str
    view: torch.Tensor
    parameter: torch.Tensor

class FrozenSpecies:
    def __init__(self, slices, absent_indices):
        self.entries = []
        for spec in slices:
            view, param = spec.view, spec.parameter
            if view.untyped_storage().data_ptr() != param.untyped_storage().data_ptr():
                raise ValueError('species layout must be a view of the optimized parameter')
            index = torch.as_tensor(absent_indices, dtype=torch.long, device=param.device)
            if not len(index) or len(index.unique()) != len(index):
                raise ValueError('nonempty unique absent species indices required')
            axes = view.detach().index_select(0, index).clone()
            # Derive a parameter-layout mask through a view with the same strides.
            flags = torch.zeros_like(param, memory_format=torch.contiguous_format, dtype=torch.bool)
            if not param.is_contiguous() or param.storage_offset() != 0:
                raise ValueError('contiguous underlying parameter required')
            flags.as_strided(view.shape, view.stride(), storage_offset=view.storage_offset()).index_fill_(0, index, True)
            self.entries.append((view, param, index, axes, flags))
            if param.requires_grad:
                param.register_hook(lambda grad, mask=flags: grad.masked_fill(mask, 0))

    @torch.no_grad()
    def after_step(self, optimizer):
        for view, param, index, snapshot, flags in self.entries:
            view.index_copy_(0, index, snapshot)
            for value in optimizer.state.get(param, {}).values():
                if torch.is_tensor(value) and value.shape == param.shape:
                    value.masked_fill_(flags, 0)

def generate_probes(training_structures, absent_atomic_numbers, *, seed, count=256, radius_fraction=0.75):
    """Seeded one-site interventions on train geometries; collisions checked with PBC."""
    if not training_structures or not absent_atomic_numbers or not 0 < radius_fraction <= 1:
        raise ValueError('training structures, supported absent species and positive radius threshold required')
    rng = np.random.default_rng(seed)
    absent = np.array(sorted(set(absent_atomic_numbers)), dtype=int)
    seen, probes, record = set(), [], []
    for _ in range(max(1000, count * 150)):
        i = int(rng.integers(len(training_structures)))
        atoms = training_structures[i]
        j = int(rng.integers(len(atoms)))
        z = int(rng.choice(absent))
        key = (i, j, z)
        if key in seen: continue
        seen.add(key)
        if np.isin(atoms.numbers, absent).any():
            raise ValueError('training input contains declared absent element')
        _, d = get_distances(atoms.positions[j:j+1], atoms.positions, cell=atoms.cell, pbc=atoms.pbc)
        keep = np.arange(len(atoms)) != j
        if np.any(d[0,keep] < radius_fraction*(covalent_radii[z]+covalent_radii[atoms.numbers[keep]])):
            continue
        if atoms.pbc.any():
            cell, _ = minkowski_reduce(atoms.cell, atoms.pbc)
            if np.linalg.norm(np.asarray(cell)[atoms.pbc], axis=1).min() < 2*radius_fraction*covalent_radii[z]:
                continue
        probe = atoms.copy()
        probe.calc = None
        probe.numbers[j] = z
        probes.append(probe)
        record.append(dict(training_index=i, site=j, original_z=int(atoms.numbers[j]), replacement_z=z))
        if len(probes) == count: return probes, record
    raise ValueError(f'only {len(probes)}/{count} distinct admissible probes')

def force_consistency(student_forces, frozen_teacher_forces):
    if student_forces.shape != frozen_teacher_forces.shape or student_forces.shape[-1] != 3:
        raise ValueError('teacher and student Cartesian forces must be aligned')
    return (student_forces - frozen_teacher_forces.detach()).square().mean()

class IrrepCovariance:
    """Pool m components of an irrep, retaining its multiplicity (channel) space."""
    def __init__(self, multiplicity):
        self.gram = torch.zeros((multiplicity, multiplicity), dtype=torch.float64)
        self.samples = 0
    @torch.no_grad()
    def observe(self, activations):
        if activations.ndim != 3 or activations.shape[1] != self.gram.shape[0]:
            raise ValueError('expected [observations, multiplicities, 2*l+1]')
        x = activations.detach().to(dtype=torch.float64,device='cpu').transpose(1,2).reshape(-1, self.gram.shape[0])
        self.gram.add_(x.T @ x)
        self.samples += len(x)
    def basis(self, fraction=0.95):
        if not self.samples or not 0 < fraction <= 1: raise ValueError('invalid calibration')
        eig, vec = torch.linalg.eigh(self.gram / self.samples)
        eig, vec = eig.flip(0).clamp_min(0), vec.flip(1)
        if not eig[0]: return vec[:, :0]
        target = eig.sum()*fraction
        rank = min(len(eig), int(torch.searchsorted(eig.cumsum(0),target))+1)
        return vec[:, :rank].contiguous()

def nullspace_gradient(grad, basis, channel_axis):
    """Apply I-UU^T along the input multiplicity axis of one verified equivariant path."""
    a = grad.movedim(channel_axis,-1)
    u = basis.to(a)
    if a.shape[-1] != u.shape[0]: raise ValueError('wrong input multiplicity')
    return (a - ((a @ u) @ u.T)).movedim(-1,channel_axis)

def set_readout_warmup(model, head_names, epoch, warmup_epochs=3):
    """Call before optimizer construction or include all parameters in its original groups."""
    if epoch < 1 or not head_names: raise ValueError('epoch is one-indexed; explicit readout names required')
    for name, param in model.named_parameters():
        param.requires_grad_(epoch > warmup_epochs or name in head_names)



class PresentResidual(torch.nn.Module):
    """Parent-anchored atomic reference energy offset learning zero-initialized active residuals on seen species."""
    def __init__(self, parent_e0: torch.Tensor, seen_indices):
        super().__init__()
        self.register_buffer("parent_e0", parent_e0.detach().clone())
        self.register_buffer("seen", torch.as_tensor(seen_indices, device=parent_e0.device, dtype=torch.long))
        self.delta = torch.nn.Parameter(parent_e0.new_zeros(len(self.seen)))

    def effective(self) -> torch.Tensor:
        return self.parent_e0.reshape(-1).index_add(0, self.seen, self.delta).reshape_as(self.parent_e0)

    def forward(self, one_hot_species: torch.Tensor) -> torch.Tensor:
        return one_hot_species @ torch.atleast_2d(self.effective()).T.to(one_hot_species)


class MatrixLoRA(torch.nn.Module):
    """Frozen-base low-rank linear adapter (`W + A B / r`)."""
    def __init__(self, weight: torch.Tensor, rank: int = 4):
        super().__init__()
        r = min(rank, *weight.shape)
        self.a = torch.nn.Parameter(weight.new_empty(weight.shape[0], r).normal_(0.0, 0.001))
        self.b = torch.nn.Parameter(weight.new_zeros(r, weight.shape[1]))
        self.rank = r

    def forward(self, weight: torch.Tensor) -> torch.Tensor:
        return weight + (self.a @ self.b) / self.rank


class PresentDelta(torch.nn.Module):
    """Parametrization adding trainable active-element reference offsets while holding absent elements at parent values."""
    def __init__(self, original: torch.Tensor, indices, axis: int, initial, modal: int | None = None):
        super().__init__()
        self.axis = axis
        self.modal = modal
        self.register_buffer("indices", torch.as_tensor(indices, device=original.device, dtype=torch.long))
        self.delta = torch.nn.Parameter(original.new_tensor(initial))

    def forward(self, original: torch.Tensor) -> torch.Tensor:
        out = original.clone()
        if self.modal is not None:
            active = original[self.modal].index_select(0, self.indices) + self.delta
            out[self.modal].index_copy_(0, self.indices, active)
        else:
            shape = list(original.shape)
            shape[self.axis] = len(self.indices)
            active = original.index_select(self.axis, self.indices) + self.delta.reshape(shape)
            out.index_copy_(self.axis, self.indices, active)
        return out


def fit_active_reference_offsets(
    training_structures,
    z_to_row: dict[int, int],
    parent_reference: torch.Tensor,
    *,
    anchored: bool,
    energy_key: str = "REF_energy",
) -> dict[str, object]:
    """Fit unweighted least-squares reference-energy adjustments on active species only.

    When `anchored=True`, absent species remain at their parent reference energies and `delta_active`
    gives the active-element least-squares residual over the parent reference vector. When `anchored=False`
    (the standard MACE baseline protocol), absent reference entries are zeroed and active species are
    refitted by unweighted least squares on training structures.
    """
    parent_1d = parent_reference.detach().cpu().double().numpy().reshape(-1)
    n_rows = int(parent_1d.size)
    counts = np.zeros((len(training_structures), n_rows), dtype=np.float64)
    targets = np.zeros(len(training_structures), dtype=np.float64)
    active_z_set: set[int] = set()
    for i, atoms in enumerate(training_structures):
        if energy_key not in atoms.info:
            raise ValueError(f"Missing {energy_key!r} label on training structure {i}")
        targets[i] = float(atoms.info[energy_key])
        for z_raw in atoms.numbers:
            z = int(z_raw)
            if z not in z_to_row:
                raise ValueError(f"Atomic number Z={z} absent from species row map.")
            active_z_set.add(z)
            counts[i, int(z_to_row[z])] += 1.0
    active_z = sorted(active_z_set)
    seen_rows = [int(z_to_row[z]) for z in active_z]
    if len(set(seen_rows)) != len(seen_rows):
        raise ValueError("Duplicate row indices in active species row mapping.")
    base = parent_1d.copy() if anchored else np.zeros_like(parent_1d)
    delta_active, _, rank, _ = np.linalg.lstsq(counts[:, seen_rows], targets - counts @ base, rcond=None)
    full_vector = base.copy()
    full_vector[seen_rows] += delta_active
    return {
        "active_atomic_numbers": active_z,
        "seen_rows": seen_rows,
        "delta_active": delta_active.astype(np.float32),
        "full_reference_vector": full_vector.astype(np.float32),
        "rank": int(rank),
    }


def export_canonical_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Export a canonical `state_dict` evaluating `PresentResidual.effective()` and active parametrizations (`PresentDelta`, `MatrixLoRA`, `PathLoRA`) without mutating `model`."""
    raw_state = model.state_dict()
    param_overrides: dict[str, torch.Tensor] = {}
    strip_prefixes: list[str] = []
    for mod_name, module in model.named_modules():
        p_dict = getattr(module, "parametrizations", None)
        if isinstance(p_dict, torch.nn.ModuleDict):
            base_prefix = f"{mod_name}." if mod_name else ""
            for pname in p_dict.keys():
                strip_prefixes.append(f"{base_prefix}parametrizations.{pname}.")
                param_overrides[f"{base_prefix}{pname}"] = getattr(module, pname).detach().cpu().contiguous()
    state: dict[str, torch.Tensor] = {}
    for k, v in raw_state.items():
        if any(k.startswith(pref) for pref in strip_prefixes):
            continue
        state[k] = v.detach().cpu().contiguous()
    state.update(param_overrides)
    ae_fn = getattr(model, "atomic_energies_fn", None)
    if isinstance(ae_fn, PresentResidual):
        for k in list(state):
            if k.startswith("atomic_energies_fn."):
                del state[k]
        state["atomic_energies_fn.atomic_energies"] = ae_fn.effective().detach().cpu().contiguous()
    return state


class PathLoRA(torch.nn.Module):
    """Independent scalar channel low-rank factors (`A B / r`) for each weighted `e3nn` equivariant instruction."""
    def __init__(self, module: torch.nn.Module, rank: int = 4):
        super().__init__()
        if (
            not getattr(module, "internal_weights", True)
            or not hasattr(module, "weight")
            or module.weight is None
            or module.weight.numel() == 0
        ):
            raise ValueError("PathLoRA requires an equivariant module with non-empty internal_weights.")
        self.layout = []
        self.a = torch.nn.ParameterList()
        self.b = torch.nn.ParameterList()
        for i, ins in enumerate(module.instructions):
            if not getattr(ins, "has_weight", True):
                continue
            view = module.weight_view_for_instruction(i)
            if view.ndim != 2:
                raise ValueError("PathLoRA requires 2D [input_multiplicity, output_multiplicity] e3nn instruction paths.")
            r = min(rank, *view.shape)
            self.layout.append((view.storage_offset() - module.weight.storage_offset(), tuple(view.shape), r))
            self.a.append(torch.nn.Parameter(view.new_empty(view.shape[0], r).normal_(0.0, 0.001)))
            self.b.append(torch.nn.Parameter(view.new_zeros(r, view.shape[1])))
        if not self.layout:
            raise ValueError("PathLoRA requires at least one weighted 2D instruction path.")

    def forward(self, weight: torch.Tensor) -> torch.Tensor:
        update = torch.zeros_like(weight)
        for (start, shape, r), a, b in zip(self.layout, self.a, self.b, strict=True):
            update.narrow(0, start, shape[0] * shape[1]).view(shape).copy_((a @ b) / r)
        return weight + update


def l2sp_penalty(model: torch.nn.Module, initial_params: dict[str, torch.Tensor], alpha: float) -> torch.Tensor:
    """Pretrained-weight L2-SP penalty `alpha * sum_p ||p - p_0||_2^2` (without 1/2 factor)."""
    terms = [
        (param - initial_params[name]).square().sum()
        for name, param in model.named_parameters()
        if param.requires_grad and name in initial_params
    ]
    if not terms:
        return torch.tensor(0.0)
    return float(alpha) * torch.stack(terms).sum()


def saft_training_step(
    optimizer: torch.optim.Optimizer,
    locker: FrozenSpecies,
    data_loss: torch.Tensor,
    *,
    student_probe_forces: torch.Tensor | None = None,
    teacher_probe_forces: torch.Tensor | None = None,
    lambda_force: float = 1.0,
    projector=None,
) -> float:
    """Execute one SAFT update: combine target data loss with optional probe force-matching, mask absent gradients, step, and project absent slices + moments."""
    optimizer.zero_grad()
    total_loss = data_loss
    if student_probe_forces is not None and teacher_probe_forces is not None and lambda_force > 0.0:
        total_loss = total_loss + float(lambda_force) * force_consistency(student_probe_forces, teacher_probe_forces)
    before = projector.before_step() if projector is not None else None
    total_loss.backward()
    optimizer.step()
    if projector is not None and before is not None:
        projector.after_step(before)
    locker.after_step(optimizer)
    return float(total_loss.detach().cpu())


def select_single_setting_minimax(
    candidates: dict[str, dict[str, float]],
    axes: tuple[str, ...] | None = None,
) -> dict:
    """Select `c* = argmin_c max_j m_j(c) / min_{c'} m_j(c')` with ties broken by mean ratio, then lexicographic method name."""
    if not candidates:
        raise ValueError("Nonempty candidate dictionary required.")
    if axes is None:
        axes = ("valid_force_MAE_eV_A", "valid_energy_MAE_eV_atom", "absent_force_MAE_eV_A", "mixed_force_MAE_eV_A")
    axis_mins = {ax: min(float(candidates[c][ax]) for c in candidates) for ax in axes}
    if any(v <= 0.0 for v in axis_mins.values()):
        raise ValueError("Calibration metrics must be strictly positive.")
    scored = {}
    for name, metrics in candidates.items():
        ratios = {ax: float(metrics[ax]) / axis_mins[ax] for ax in axes}
        scored[name] = {
            "max_ratio": max(ratios.values()),
            "mean_ratio": sum(ratios.values()) / float(len(ratios)),
            "ratios": ratios,
        }
    winner = min(scored, key=lambda k: (scored[k]["max_ratio"], scored[k]["mean_ratio"], k))
    return {
        "winner_method": winner,
        "winner_max_ratio": scored[winner]["max_ratio"],
        "winner_mean_ratio": scored[winner]["mean_ratio"],
        "candidates": scored,
    }
