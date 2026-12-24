"""Slice-Anchored Fine-Tuning (SAFT) and unseen-chemistry diagnostic / recovery toolkit."""
from __future__ import annotations

import importlib

from .static_checkpoint import (
    DEFAULT_PYTORCH_WEIGHTS_ONLY_ALLOWLIST,
    Refusal,
    StaticPickle,
    classify_weights_only_globals,
    inspect_checkpoint,
    mace_safetensors_view_specs,
    parse_safetensors,
    read_safetensors_tensor,
    read_tensor,
    verify_safetensors_absent_bit_identity,
)

_INVERSE_EXPORTS = {
    "coupled_zero_grad_trajectories",
    "decoupled_zero_grad_retention",
    "fit_stratified_gennorm_dose",
    "fit_unstratified_priors_dose",
    "invertible_branch",
    "recover_coordinates_bracketed",
}

_ANCHORING_EXPORTS = {
    "SliceView",
    "FrozenSpecies",
    "PresentResidual",
    "PresentDelta",
    "fit_active_reference_offsets",
    "export_canonical_state_dict",
    "MatrixLoRA",
    "PathLoRA",
    "IrrepCovariance",
    "nullspace_gradient",
    "set_readout_warmup",
    "l2sp_penalty",
    "generate_probes",
    "force_consistency",
    "saft_training_step",
    "select_single_setting_minimax",
}

_ARCHITECTURES_EXPORTS = {
    "EquivariantNullspaceProjection",
    "extract_species_row_map",
    "mace_force_bearing_species_views",
    "mace_species_views",
    "mace_invariant_views_18",
    "mace_transplant_slices",
    "chgnet_species_views",
    "chgnet_transplant_slices",
    "sevennet_species_views",
    "sevennet_transplant_slices",
    "mattersim_species_views",
    "nonmace_species_views",
    "nonmace_transplant_slices",
    "build_saft_locker",
}

__all__ = [
    "DEFAULT_PYTORCH_WEIGHTS_ONLY_ALLOWLIST",
    "Refusal",
    "StaticPickle",
    "inspect_checkpoint",
    "parse_safetensors",
    "read_tensor",
    "read_safetensors_tensor",
    "classify_weights_only_globals",
    "mace_safetensors_view_specs",
    "verify_safetensors_absent_bit_identity",
    *sorted(_INVERSE_EXPORTS),
    *sorted(_ANCHORING_EXPORTS),
    *sorted(_ARCHITECTURES_EXPORTS),
]


def __getattr__(name: str):
    if name in _INVERSE_EXPORTS:
        mod = importlib.import_module(".inverse_recovery", __name__)
        return getattr(mod, name)
    if name in _ANCHORING_EXPORTS:
        mod = importlib.import_module(".anchoring", __name__)
        return getattr(mod, name)
    if name in _ARCHITECTURES_EXPORTS:
        mod = importlib.import_module(".architectures", __name__)
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
