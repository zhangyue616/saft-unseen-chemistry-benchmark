"""End-to-end pure-CPU unit tests for StaticPickle, blind inverse recovery, SAFT anchoring, architectures, and physical metrics."""
from __future__ import annotations

import json
import pickle
from pathlib import Path
import struct
import sys
import tempfile
import unittest
import unittest.mock
import zipfile

from ase import Atoms
from ase.build import bulk
from ase.calculators.calculator import Calculator, all_changes
import io
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from saft import (  # noqa: E402
    DEFAULT_PYTORCH_WEIGHTS_ONLY_ALLOWLIST,
    Refusal,
    StaticPickle,
    classify_weights_only_globals,
    coupled_zero_grad_trajectories,
    decoupled_zero_grad_retention,
    fit_stratified_gennorm_dose,
    fit_unstratified_priors_dose,
    inspect_checkpoint,
    mace_safetensors_view_specs,
    recover_coordinates_bracketed,
    verify_safetensors_absent_bit_identity,
)
from saft.anchoring import (  # noqa: E402
    FrozenSpecies,
    PresentResidual,
    SliceView,
    force_consistency,
    generate_probes,
    saft_training_step,
    select_single_setting_minimax,
)
from saft.architectures import (  # noqa: E402
    EquivariantNullspaceProjection,
    build_saft_locker,
    chgnet_species_views,
    chgnet_transplant_slices,
    mace_force_bearing_species_views,
    mace_invariant_views_18,
    mace_species_views,
    mace_transplant_slices,
    mattersim_species_views,
    sevennet_transplant_slices,
)
from saft.physical_metrics import (  # noqa: E402
    bose_einstein_vibrational_helmholtz_mev_atom,
    build_initial_nacl_box,
    equal_prefactor_arrhenius_rate_ratio_300K,
    evaluate_harmonic_phonon_stability,
    evaluate_phonopy_supercell_crystal,
    evaluate_torsion_scan_24pt,
    neb_metrics,
    paired_bootstrap_ci,
    periodic_rdf,
    pooled_ion_force_rmse,
    run_langevin_nacl_md,
    torsion_metrics,
)


def _write_safetensors(path: Path, tensors: dict[str, np.ndarray]) -> None:
    header = {}
    blobs = []
    offset = 0
    for k, arr in tensors.items():
        a = np.ascontiguousarray(arr)
        dt = "F32" if a.dtype == np.float32 else "F64"
        raw = a.tobytes()
        header[k] = {"dtype": dt, "shape": list(a.shape), "data_offsets": [offset, offset + len(raw)]}
        blobs.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + b"".join(blobs))


class _ZeroForceCalc(Calculator):
    implemented_properties = ["energy", "forces"]

    def calculate(self, atoms=None, properties=("energy", "forces"), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        self.results["energy"] = 0.0
        self.results["forces"] = np.zeros((len(self.atoms), 3), dtype=np.float64)


class TestCoreAlgorithms(unittest.TestCase):
    def test_static_pickle_sets_safetensors_and_pytorch_weights_only_allowlist(self) -> None:
        self.assertEqual(len(DEFAULT_PYTORCH_WEIGHTS_ONLY_ALLOWLIST), 144)
        safe_buf = io.BytesIO()
        torch.save({"w": torch.arange(4, dtype=torch.float32)}, safe_buf)
        safe_buf.seek(0)
        loaded_safe = torch.load(safe_buf, weights_only=True)
        self.assertTrue(torch.equal(loaded_safe["w"], torch.arange(4, dtype=torch.float32)))
        unsafe_buf = io.BytesIO()
        torch.save({"arr": np.arange(3, dtype=np.float32)}, unsafe_buf)
        unsafe_buf.seek(0)
        with self.assertRaises(pickle.UnpicklingError):
            torch.load(unsafe_buf, weights_only=True)
        self.assertIn("torch Tensor", DEFAULT_PYTORCH_WEIGHTS_ONLY_ALLOWLIST)
        self.assertIn("torch.nn.parameter Parameter", DEFAULT_PYTORCH_WEIGHTS_ONLY_ALLOWLIST)
        self.assertIn("collections Counter", DEFAULT_PYTORCH_WEIGHTS_ONLY_ALLOWLIST)
        self.assertNotIn("builtins getattr", DEFAULT_PYTORCH_WEIGHTS_ONLY_ALLOWLIST)
        self.assertNotIn("numpy ndarray", DEFAULT_PYTORCH_WEIGHTS_ONLY_ALLOWLIST)
        self.assertNotIn("numpy dtype", DEFAULT_PYTORCH_WEIGHTS_ONLY_ALLOWLIST)

        # Non-empty Python set (`EMPTY_SET` + `ADDITEMS`)
        set_obj = StaticPickle().run(pickle.dumps({"H", "Li", "O"}, protocol=4))
        self.assertIsInstance(set_obj, set)
        self.assertEqual(set_obj, {"H", "Li", "O"})

        with tempfile.TemporaryDirectory() as td:
            sf_parent = Path(td) / "parent.safetensors"
            sf_child = Path(td) / "child.safetensors"
            w_p = np.arange(80, dtype=np.float32).reshape(10, 8)
            w_c = w_p.copy()
            w_c[[0, 1]] += 2.5
            g_s = np.array([1.25], dtype=np.float32)
            _write_safetensors(sf_parent, {"embedding": w_p, "scale": g_s})
            _write_safetensors(sf_child, {"embedding": w_c, "scale": g_s})

            rep = inspect_checkpoint(sf_parent)
            self.assertEqual(rep["format"], "safetensors")
            self.assertEqual(rep["static_status"], "parsed")
            self.assertFalse(rep["checkpoint_code_executed"])

            bit_rep = verify_safetensors_absent_bit_identity(
                sf_child,
                sf_parent,
                absent_indices=[2, 3, 4, 5, 6, 7, 8, 9],
                species_tensor_axes={"embedding": 0},
                global_scalar_keys=("scale",),
            )
            self.assertEqual(bit_rep["absent_species_checked_scalars"], 64)
            self.assertEqual(bit_rep["global_checked_scalars"], 1)
            self.assertEqual(bit_rep["bitwise_unequal_numerator"], 0)

            payload = b"cos\nsystem\n(S'echo_never_executed'\ntR."
            vm = StaticPickle()
            root = vm.run(payload)
            self.assertIn("os system", vm.globals)
            self.assertEqual(root.name, "os system")
            cls_bad = classify_weights_only_globals(vm.globals)
            self.assertFalse(cls_bad["within_default_allowlist"])
            self.assertIn("os system", cls_bad["nondefault_globals"])
            cls_ok = classify_weights_only_globals(["collections OrderedDict", "torch FloatStorage", "torch Tensor"])
            self.assertTrue(cls_ok["within_default_allowlist"])
            cls_np = classify_weights_only_globals(["numpy ndarray", "numpy dtype"])
            self.assertFalse(cls_np["within_default_allowlist"])

            ts_zip = Path(td) / "scripted.pt"
            with zipfile.ZipFile(ts_zip, "w") as zf:
                zf.writestr("archive/constants.pkl", pickle.dumps({"a": 1}, protocol=4))
                zf.writestr("archive/code/__torch__.py", "def forward(x): return x\n")
            self.assertEqual(inspect_checkpoint(ts_zip)["format"], "torchscript_zip")

            non_ts_zip = Path(td) / "not_scripted.pt"
            with zipfile.ZipFile(non_ts_zip, "w") as zf:
                zf.writestr("archive/notconstants.pkl", pickle.dumps({"a": 1}, protocol=4))
                zf.writestr("archive/code/__torch__.py", "def forward(x): return x\n")
            self.assertEqual(inspect_checkpoint(non_ts_zip)["format"], "torch_pickle_zip")

            import saft.static_checkpoint as sc
            orig_max = sc.MAX_OPS
            try:
                sc.MAX_OPS = 3
                with self.assertRaises(Refusal):
                    StaticPickle().run(pickle.dumps([1, 2, 3, 4], protocol=4))
            finally:
                sc.MAX_OPS = orig_max

    def test_blind_dose_estimation_recovery_accuracy_and_unidentifiable_horizon(self) -> None:
        rng = np.random.default_rng(42)
        true_steps = 2500
        lr, wd = 1e-4, 5e-7
        parent_slices = {}
        damaged_slices = {}
        for z in range(10, 26):
            w0 = (rng.normal(0.0, 0.08 * (1.0 + 0.05 * z), size=1024)).astype(np.float32)
            w0[w0 == 0.0] = 1e-3
            _, mag_term = next(coupled_zero_grad_trajectories(np.abs(w0), [true_steps], lr=lr, decay=wd, amsgrad=True))
            w_child = np.copysign(mag_term.astype(np.float32), w0)
            parent_slices[("prod", z)] = w0
            damaged_slices[("prod", z)] = w_child

        fit = fit_stratified_gennorm_dose(damaged_slices, lr=lr, decay=wd, amsgrad=True)
        self.assertEqual(fit["status"], "IDENTIFIED")
        est_steps = fit["best"]["steps"]
        self.assertLess(abs(est_steps - true_steps) / true_steps, 0.08)

        orig_z25 = parent_slices[("prod", 25)].copy()
        sample = damaged_slices[("prod", 25)].copy()
        rec_known, _, diag_known = recover_coordinates_bracketed({"g0": sample}, true_steps, lr=lr, decay=wd, amsgrad=True)
        above_floor = np.abs(sample) > float(diag_known["branch_floor"])
        self.assertGreater(int(np.count_nonzero(above_floor)), 50)
        self.assertLess(float(np.max(np.abs(rec_known["g0"][above_floor] - orig_z25[above_floor]))), 1e-4)

        sub_words = np.array([1, 7, 1023, (1 << 31) | 19], dtype=np.uint32)
        sample[:4] = sub_words.view(np.float32)
        recovered, counts, _ = recover_coordinates_bracketed({"g0": sample}, est_steps, lr=lr, decay=wd, amsgrad=True)
        self.assertTrue(np.array_equal(recovered["g0"][:4].view(np.uint32), sub_words))
        self.assertEqual(counts["g0"]["subnormal_nonzero"], 4)

        saturated = {("prod", z): np.full(256, np.uint32(5).view(np.float32), dtype=np.float32) for z in range(4)}
        sat_fit = fit_stratified_gennorm_dose(saturated, lr=lr, decay=wd, amsgrad=True)
        self.assertEqual(sat_fit["status"], "UNIDENTIFIABLE")

        adamw_out = decoupled_zero_grad_retention(orig_z25, steps=34650, lr=lr, weight_decay=wd)
        self.assertEqual(int(np.count_nonzero(np.abs(adamw_out) < np.finfo(np.float32).tiny)), 0)

        # Verify explicit custom (beta1, beta2, eps) threading through dose estimation and coordinate recovery
        custom_slices = {}
        for z in range(10, 18):
            w0_c = parent_slices[("prod", z)]
            _, mag_c = next(
                coupled_zero_grad_trajectories(
                    np.abs(w0_c), [1200], lr=lr, decay=wd, beta1=0.85, beta2=0.99, eps=1e-7, amsgrad=False
                )
            )
            custom_slices[("prod", z)] = np.copysign(mag_c.astype(np.float32), w0_c)
        fit_custom = fit_stratified_gennorm_dose(
            custom_slices, lr=lr, decay=wd, beta1=0.85, beta2=0.99, eps=1e-7, amsgrad=False
        )
        self.assertEqual(fit_custom["status"], "IDENTIFIED")
        rec_c, _, diag_c = recover_coordinates_bracketed(
            {"g0": custom_slices[("prod", 12)]}, 1200, lr=lr, decay=wd, beta1=0.85, beta2=0.99, eps=1e-7, amsgrad=False
        )
        ok_c = np.abs(custom_slices[("prod", 12)]) > float(diag_c["branch_floor"])
        self.assertLess(float(np.max(np.abs(rec_c["g0"][ok_c] - parent_slices[("prod", 12)][ok_c]))), 1e-4)

    def test_saft_frozen_species_nullspace_step_and_mace_18_safetensors_views(self) -> None:
        torch.manual_seed(7)
        weight = torch.nn.Parameter(torch.randn(12, 16, dtype=torch.float32))
        parent_copy = weight.detach().clone()
        absent_idx = [2, 5, 7, 9, 11]
        locker = FrozenSpecies([SliceView("species_table", weight, weight)], absent_idx)
        opt = torch.optim.Adam([weight], lr=1e-3, weight_decay=1e-2, amsgrad=True)

        f_s = torch.ones((6, 3), requires_grad=True)
        f_t = torch.zeros((6, 3))
        for _ in range(10):
            data_loss = weight.square().sum()
            saft_training_step(
                opt,
                locker,
                data_loss,
                student_probe_forces=f_s,
                teacher_probe_forces=f_t,
                lambda_force=0.5,
            )

        a_now = weight.detach()[absent_idx].numpy().view(np.uint32)
        a_ref = parent_copy[absent_idx].numpy().view(np.uint32)
        self.assertEqual(int(np.count_nonzero(a_now != a_ref)), 0)
        self.assertTrue(torch.all(weight.grad[absent_idx] == 0.0))
        for st_key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
            self.assertTrue(torch.all(opt.state[weight][st_key][absent_idx] == 0.0))

        # Verify EquivariantNullspaceProjection projects nonlinear Adam step deltas even when zero_grad() clears p.grad=None
        class _TrunkModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.atom_embedding = torch.nn.Embedding(6, 8)
                self.trunk = torch.nn.Linear(8, 8, bias=False)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.trunk(x)

        trunk_mod = _TrunkModel()
        proj = EquivariantNullspaceProjection(trunk_mod, "chgnet")
        probe_dir = torch.zeros(4, 8, dtype=torch.float32)
        probe_dir[:, 0] = 3.0
        probe_dir[:, 1] = -2.0
        _ = trunk_mod(probe_dir)
        rec_ns = proj.finish(coverage=0.95)
        self.assertEqual(rec_ns["trunk"]["protected_ranks"], [1])
        u_vec = torch.tensor([3.0, -2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32)
        u_vec = u_vec / torch.linalg.norm(u_vec)
        emb_locker = FrozenSpecies([SliceView("emb", trunk_mod.atom_embedding.weight, trunk_mod.atom_embedding.weight)], [2, 3, 4, 5])
        opt_ns = torch.optim.Adam(trunk_mod.parameters(), lr=5e-2)
        w_init = trunk_mod.trunk.weight.detach().clone()
        for step_i in range(4):
            inp = torch.randn(5, 8, dtype=torch.float32) + float(step_i + 1)
            loss_ns = trunk_mod(inp).square().sum()
            saft_training_step(opt_ns, emb_locker, loss_ns, projector=proj)
        delta_w = trunk_mod.trunk.weight.detach() - w_init
        self.assertGreater(float(torch.linalg.norm(delta_w)), 1e-3)
        self.assertLess(float(torch.linalg.norm(delta_w @ u_vec)), 1e-6)

        # Verify EquivariantNullspaceProjection skips MACE species-sliced layers (`node_embedding`, `products`, `skip_tp`)
        class _MaceProjCheck(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.node_embedding = torch.nn.Module()
                self.node_embedding.linear = torch.nn.Linear(8, 8, bias=False)
                b0 = torch.nn.Module()
                b0.skip_tp = torch.nn.Linear(8, 8, bias=False)
                b0.linear = torch.nn.Linear(8, 8, bias=False)
                self.interactions = torch.nn.ModuleList([b0])

        mp_chk = _MaceProjCheck()
        proj_m = EquivariantNullspaceProjection(mp_chk, "mace")
        self.assertEqual(set(proj_m.layers.keys()), {"interactions.0.linear"})

        # Mock MACE with realistic uniform channel multiplicity c=4 across node_embedding and 5 skip_tp paths
        class _IrrepMock:
            def __init__(self, n: int):
                self.num_irreps = n
                self.dim = n

        class _SkipTPMock(torch.nn.Module):
            def __init__(self, n: int, c: int, n_paths: int):
                super().__init__()
                self.irreps_in2 = _IrrepMock(n)
                self.weight = torch.nn.Parameter(torch.randn(n_paths * c * n * c, dtype=torch.float32))
                self._n = n
                self._c = c
                self._n_paths = n_paths

            def weight_views(self):
                blk = self._c * self._n * self._c
                for p_i in range(self._n_paths):
                    yield self.weight[p_i * blk : (p_i + 1) * blk].view(self._c, self._n, self._c)

        class _MockMACE(torch.nn.Module):
            def __init__(self, n: int = 6, c: int = 4):
                super().__init__()
                self.register_buffer("atomic_numbers", torch.arange(1, n + 1, dtype=torch.long))
                self.node_embedding = torch.nn.Module()
                self.node_embedding.linear = torch.nn.Module()
                self.node_embedding.linear.irreps_in = _IrrepMock(n)
                self.node_embedding.linear.weight = torch.nn.Parameter(torch.randn(n * c, dtype=torch.float32))
                self.products = torch.nn.ModuleList()
                for n_c in (2, 1):
                    prod_m = torch.nn.Module()
                    prod_m.symmetric_contractions = torch.nn.Module()
                    cs = torch.nn.ModuleList()
                    for _ in range(n_c):
                        cm = torch.nn.Module()
                        cm.weights_max = torch.nn.Parameter(torch.randn(n, 4, c, dtype=torch.float32))
                        cm.weights = torch.nn.ParameterList([torch.nn.Parameter(torch.randn(n, 2, c, dtype=torch.float32)) for _ in range(2)])
                        cs.append(cm)
                    prod_m.symmetric_contractions.contractions = cs
                    self.products.append(prod_m)
                b0 = torch.nn.Module()
                b0.skip_tp = _SkipTPMock(n, c, 4)
                b1 = torch.nn.Module()
                b1.skip_tp = _SkipTPMock(n, c, 1)
                self.interactions = torch.nn.ModuleList([b0, b1])
                self.atomic_energies_fn = torch.nn.Module()
                self.atomic_energies_fn.register_buffer("atomic_energies", torch.linspace(-8.0, -1.0, n, dtype=torch.float32))
                self.scale_shift = torch.nn.Module()
                self.scale_shift.register_buffer("scale", torch.tensor(1.0, dtype=torch.float32))
                self.scale_shift.register_buffer("shift", torch.tensor(0.0, dtype=torch.float32))

        donor = _MockMACE(6, 4)
        recv = _MockMACE(6, 4)
        views_16 = list(mace_species_views(donor))
        self.assertEqual(len(views_16), 16)
        inv_18 = mace_invariant_views_18(donor)
        self.assertEqual(len(inv_18["species_views"]) + len(inv_18["global_scalars"]), 18)

        # Initialize recv from donor (including global scale_shift), mutate present species [0, 1, 2, 3] and absent E0[4], then transplant absent [4, 5] slices
        recv.load_state_dict(donor.state_dict())
        self.assertTrue(torch.equal(recv.scale_shift.scale, donor.scale_shift.scale))
        self.assertTrue(torch.equal(recv.scale_shift.shift, donor.scale_shift.shift))
        with torch.no_grad():
            for sv in mace_species_views(recv):
                sv.view[[0, 1, 2, 3]] += 3.25
            recv.atomic_energies_fn.atomic_energies[4] = 999.0
        mace_transplant_slices(recv, donor, absent_indices=[4, 5])

        with tempfile.TemporaryDirectory() as td:
            p_sf = Path(td) / "mace_parent.safetensors"
            c_sf = Path(td) / "mace_child.safetensors"
            _write_safetensors(p_sf, {k: v.detach().cpu().numpy() for k, v in donor.state_dict().items() if k != "atomic_numbers"})
            _write_safetensors(c_sf, {k: v.detach().cpu().numpy() for k, v in recv.state_dict().items() if k != "atomic_numbers"})

            skip_shapes = {
                "interactions.0.skip_tp.weight": [(4, 6, 4)] * 4,
                "interactions.1.skip_tp.weight": [(4, 6, 4)],
            }
            with self.assertRaises(Refusal):
                mace_safetensors_view_specs(c_sf, num_species=6)

            specs_16, globals_2 = mace_safetensors_view_specs(c_sf, num_species=6, skip_tp_path_shapes=skip_shapes)
            self.assertEqual(len(specs_16), 16)
            self.assertEqual(globals_2, ("scale_shift.scale", "scale_shift.shift"))
            self.assertEqual(list(specs_16.keys()), [v.name for v in views_16])

            # Missing required global scalar or atomic_energies must fail closed
            inc_sf = Path(td) / "mace_incomplete.safetensors"
            _write_safetensors(inc_sf, {k: v.detach().cpu().numpy() for k, v in recv.state_dict().items() if k not in ("atomic_numbers", "scale_shift.shift")})
            with self.assertRaises(Refusal):
                mace_safetensors_view_specs(inc_sf, num_species=6, skip_tp_path_shapes=skip_shapes)

            mace_bit = verify_safetensors_absent_bit_identity(
                c_sf,
                p_sf,
                absent_indices=[4, 5],
                species_tensor_axes=specs_16,
                global_scalar_keys=globals_2,
            )
            self.assertEqual(len(mace_bit["views"]), 18)
            self.assertEqual(mace_bit["bitwise_unequal_numerator"], 0)
            expected_abs_scalars = sum(int(v.view[[4, 5]].numel()) for v in views_16)
            self.assertEqual(mace_bit["absent_species_checked_scalars"], expected_abs_scalars)
            self.assertEqual(mace_bit["global_checked_scalars"], 2)

            # Perturb a single absent coordinate in interactions.0.skip_tp.weight:path2 -> static verifier must catch exact 1-scalar drift
            bad_state = {k: v.detach().cpu().numpy().copy() for k, v in recv.state_dict().items() if k != "atomic_numbers"}
            blk = 4 * 6 * 4
            path2_view = bad_state["interactions.0.skip_tp.weight"][2 * blk : 3 * blk].reshape(4, 6, 4)
            path2_view[1, 4, 2] += np.float32(1e-5)
            _write_safetensors(c_sf, bad_state)
            bad_bit = verify_safetensors_absent_bit_identity(c_sf, p_sf, [4, 5], specs_16, globals_2)
            self.assertEqual(bad_bit["bitwise_unequal_numerator"], 1)

        e0 = torch.linspace(-5.0, -1.0, 12, dtype=torch.float32)
        res_e0 = PresentResidual(e0, [0, 1, 3])
        res_e0.delta.data.fill_(0.25)
        self.assertTrue(torch.equal(res_e0.effective()[absent_idx], e0[absent_idx]))

        crystals = [bulk("LiCl", "rocksalt", a=5.14) * (2, 2, 2) for _ in range(6)]
        probes, meta = generate_probes(crystals, absent_atomic_numbers=[11, 19, 35], seed=123, count=12)
        self.assertEqual(len(probes), 12)
        self.assertEqual(len(meta), 12)
        self.assertAlmostEqual(float(force_consistency(f_s, f_t).detach()), 1.0, places=6)

    def test_physical_metrics_nacl_monitor_and_minimax_tie_breaker(self) -> None:
        angles = np.linspace(0.0, 345.0, 24)
        ref_e = 0.2 * (1.0 - np.cos(np.deg2rad(2.0 * angles)))
        pred_e = ref_e + 0.01
        tm = torsion_metrics(ref_e, pred_e, angles_deg=angles)
        self.assertAlmostEqual(tm["curve_mae_eV"], 0.0, places=12)

        # Reject empty angles and NaN reference energies
        with self.assertRaises(ValueError):
            evaluate_torsion_scan_24pt(ref_e, pred_e, np.array([]))
        ref_nan = ref_e.copy()
        ref_nan[3] = np.nan
        with self.assertRaises(ValueError):
            evaluate_torsion_scan_24pt(ref_nan, pred_e, angles)

        ref_two_well = np.array([2.0, 1.0, 0.0] + [4.0] * 20 + [0.5], dtype=float)
        pred_sec_well = np.ones(24, dtype=float)
        pred_sec_well[23] = 0.0
        t_flip = evaluate_torsion_scan_24pt(ref_two_well, pred_sec_well, angles)
        self.assertTrue(t_flip["dft_basin_changed"])

        nm = neb_metrics(np.array([0.0, 0.1, 0.45, 0.2, 0.02]), np.array([0.0, 0.12, 0.50, 0.22, 0.02]))
        self.assertAlmostEqual(nm["forward_barrier_error_eV"], 0.05, places=12)
        self.assertGreater(equal_prefactor_arrhenius_rate_ratio_300K(0.05), 6.5)

        # Test run_langevin_nacl_md: NaO/ClO/OO RDFs + original-water O-H covalent identity + >=100 fs production persistence
        positions = [
            [1.0, 1.0, 1.0],  # Na
            [7.0, 7.0, 7.0],  # Cl
        ]
        symbols = ["Na", "Cl"]
        mol_ids = [0, 1]
        water_origins = [[3.5, 3.5, 3.5], [3.5, 9.5, 3.5], [9.5, 3.5, 3.5], [9.5, 9.5, 9.5]]
        for w_i, (wx, wy, wz) in enumerate(water_origins, start=2):
            symbols.extend(["O", "H", "H"])
            positions.extend([[wx, wy, wz], [wx + 0.96, wy, wz], [wx, wy + 0.96, wz]])
            mol_ids.extend([w_i, w_i, w_i])
        brine_box = Atoms(symbols=symbols, positions=positions, cell=[14.0, 14.0, 14.0], pbc=True)
        brine_box.new_array("molecule_id", np.asarray(mol_ids, dtype=int))

        md_ok = run_langevin_nacl_md(
            brine_box,
            _ZeroForceCalc(),
            total_steps=260,
            equilibration_steps=40,
            save_interval=20,
            timestep_fs=0.5,
            temperature_k=1.0,
        )
        self.assertFalse(md_ok["thermal_aborted"])
        self.assertEqual(md_ok["OH_identity_diagnostics"], [])
        self.assertEqual(set(md_ok["rdf"].keys()), {"NaO", "ClO", "OO"})
        self.assertEqual(len(md_ok["rdf"]["NaO"]["r_A"]), 110)
        self.assertAlmostEqual(float(md_ok["rdf"]["NaO"]["r_A"][-1]), 5.475, places=6)

        # Stretch one original O-H bond to 1.86 A (1/4 = 25% > 20%): 180 production steps = 90 fs (<100 fs) -> 0 events; 200 production steps = 100 fs -> 1 event!
        stretched = brine_box.copy()
        stretched.positions[3, 0] += 0.90  # O at index 2, H1 at index 3 -> distance 1.86 A > 1.5 A
        md_90fs = run_langevin_nacl_md(
            stretched,
            _ZeroForceCalc(),
            total_steps=220,
            equilibration_steps=40,
            save_interval=20,
            timestep_fs=0.5,
            temperature_k=0.0,
        )
        self.assertEqual(md_90fs["OH_identity_diagnostics"], [])
        md_100fs = run_langevin_nacl_md(
            stretched,
            _ZeroForceCalc(),
            total_steps=240,
            equilibration_steps=40,
            save_interval=20,
            timestep_fs=0.5,
            temperature_k=0.0,
        )
        self.assertEqual(len(md_100fs["OH_identity_diagnostics"]), 1)
        self.assertAlmostEqual(md_100fs["OH_identity_diagnostics"][0]["observed_persistent_fs"], 100.0, places=6)

        box = bulk("NaCl", "rocksalt", a=5.64) * (3, 3, 3)
        rdf = periodic_rdf([box], species_a="Na", species_b="Cl", r_max=4.0, bins=40)
        self.assertEqual(rdf["n_frames"], 1)
        self.assertGreater(max(rdf["g_r"]), 1.0)

        mesh6 = np.array([[0.5, 1.2, 2.0, 3.4, 4.2, 5.1]])
        gamma6 = np.array([-0.02, 0.0, 0.0, 4.5, 6.2, 6.2])
        ph = evaluate_harmonic_phonon_stability(
            mesh_frequencies_thz=mesh6,
            gamma_frequencies_thz=gamma6,
            gamma_eigenvectors=np.eye(6),
            primitive_masses=np.array([7.0, 35.45]),
        )
        self.assertFalse(ph["unstable"])
        fvib = bose_einstein_vibrational_helmholtz_mev_atom(
            mesh6,
            n_primitive_atoms=2,
            gamma_frequencies_thz=np.array([0.0, 0.0, 0.0, 4.5, 6.2, 6.2]),
            gamma_eigenvectors=np.eye(6),
            primitive_masses=np.array([7.0, 35.45]),
        )
        self.assertTrue(np.isfinite(fvib))
        with self.assertRaises(ValueError):
            bose_einstein_vibrational_helmholtz_mev_atom(np.array([[1.0, 2.0, 3.0, 4.0]]), n_primitive_atoms=2)

        rmse_ion = pooled_ion_force_rmse(
            np.array([[0.1, 0.0, 0.0], [0.5, 0.5, 0.5]]),
            np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]]),
            np.array([True, False]),
        )
        self.assertAlmostEqual(rmse_ion, float(0.1 / np.sqrt(3.0)), places=12)

        mm = select_single_setting_minimax(
            {
                "a_high_mean": {
                    "valid_force_MAE_eV_A": 2.0,
                    "valid_energy_MAE_eV_atom": 2.0,
                    "absent_force_MAE_eV_A": 2.0,
                    "mixed_force_MAE_eV_A": 1.0,
                },
                "z_low_mean": {
                    "valid_force_MAE_eV_A": 1.0,
                    "valid_energy_MAE_eV_atom": 1.0,
                    "absent_force_MAE_eV_A": 1.0,
                    "mixed_force_MAE_eV_A": 2.0,
                },
            }
        )
        self.assertEqual(mm["winner_method"], "z_low_mean")

        class MockCHG(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.atom_embedding = torch.nn.Module()
                self.atom_embedding.embedding = torch.nn.Embedding(94, 16)
                self.composition_model = None

        mock_chg = MockCHG()
        self.assertEqual(len(list(chgnet_species_views(mock_chg))), 1)
        self.assertEqual(len(build_saft_locker(mock_chg, "chgnet", [1, 3, 5]).entries), 1)

        class MockMS(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.atom_embedding = torch.nn.Module()
                layer0 = torch.nn.Module()
                layer0.linear = torch.nn.Linear(95, 32)
                self.atom_embedding.mlp = torch.nn.ModuleList([layer0])
                self.normalizer = torch.nn.Module()

        mock_ms = MockMS()
        self.assertEqual(len(list(mattersim_species_views(mock_ms))), 1)
        self.assertEqual(len(build_saft_locker(mock_ms, "mattersim", [0, 84, 85]).entries), 1)

    def test_end_to_end_saft_driver_and_archive_grid_parity(self) -> None:
        import copy
        import json
        import sys
        from types import SimpleNamespace

        scripts_dir = Path(__file__).resolve().parents[1] / "scripts"
        bench_dir = Path(__file__).resolve().parents[1] / "benchmarks"
        if str(scripts_dir) not in sys.path:
            sys.path.insert(0, str(scripts_dir))
        from run_saft_finetune import (
            _build_optimizer_param_groups,
            build_benchmark_run_grid,
            build_demo_mace_like_potential,
            run_demo_training,
            run_end_to_end_saft_training,
            safe_load_parent_checkpoint,
        )
        from saft.anchoring import export_canonical_state_dict
        from saft.architectures import extract_species_row_map

        grid = build_benchmark_run_grid()
        hp = json.loads((bench_dir / "inorganic_pareto_134runs.json").read_text(encoding="utf-8"))
        op = json.loads((bench_dir / "organic_pareto_32runs.json").read_text(encoding="utf-8"))
        g_inorg = {
            (r["architecture"], r["functional"], r["method"], r["seed"], r["epoch"], r["weight_decay"])
            for r in grid["inorganic_134_runs"]
        }
        a_inorg = {
            (r["architecture"], r["functional"], r["method"], r["seed"], r["epoch"], r["weight_decay"])
            for r in hp["rows"]
        }
        self.assertEqual(len(g_inorg), 134)
        self.assertEqual(g_inorg, a_inorg)
        # Verify architecture-specific AMSGrad parity (True for MACE, False for CHGNet / SevenNet-0)
        for r in grid["inorganic_134_runs"]:
            if r["architecture"] == "mp0b3":
                self.assertTrue(r["amsgrad"])
            else:
                self.assertFalse(r["amsgrad"])
        for r in grid["organic_32_runs"]:
            self.assertTrue(r["amsgrad"])

        g_org = {
            (r["architecture"], r["functional"], r["method"], r["seed"], r["epoch"], r["weight_decay"])
            for r in grid["organic_32_runs"]
        }
        a_org = {
            (r["architecture"], r["functional"], r["method"], r["seed"], r["epoch"], r["weight_decay"])
            for r in op["rows"]
        }
        self.assertEqual(len(g_org), 32)
        self.assertEqual(g_org, a_org)

        receipt = run_demo_training(seed=0, epochs=4, probe_count=24)
        self.assertEqual(receipt["probe_count"], 24)
        self.assertEqual(receipt["bitwise_unequal_absent_scalars"], 0)
        self.assertGreater(receipt["checked_absent_scalars"], 0)
        self.assertLess(receipt["epoch_losses"][-1], receipt["epoch_losses"][0])

        # Verify MACE SAFT training -> canonical safetensors export -> static 18-view bit-identity audit round-trip
        supported_z = (1, 3, 6, 8, 11, 17, 25, 27, 28, 35)
        rng = np.random.default_rng(11)
        crystals_12 = []
        for k in range(12):
            at = bulk("LiO", "rocksalt", a=4.18) * (2, 2, 2)
            at.numbers[0] = 28
            at.numbers[2] = 25
            at.numbers[4] = 27
            if k % 4 == 1:
                at.numbers[6] = 28
            elif k % 4 == 2:
                at.numbers[6] = 25
            elif k % 4 == 3:
                at.numbers[6] = 27
                at.numbers[1] = 28
            if k >= 8:
                at.numbers[3] = 28  # replace one O site so all 5 species counts are linearly independent
            at.positions = at.positions + rng.normal(0.0, 0.03, size=at.positions.shape)
            at.info["REF_energy"] = float(-3.3 * len(at) + 0.04 * k)
            at.arrays["REF_forces"] = rng.normal(0.0, 0.1, size=(len(at), 3)).astype(np.float32)
            crystals_12.append(at)

        mace_parent = build_demo_mace_like_potential(supported_z)
        mace_child = copy.deepcopy(mace_parent)
        # Verify MACE parameter groups assign zero weight decay to node_embedding and skip_tp
        pgs = _build_optimizer_param_groups(mace_child, is_mace=True, lr=1e-4, eff_wd=5e-7, zero_decay_ids=set())
        wd0_ptrs = {id(p) for g in pgs if g["weight_decay"] == 0.0 for p in g["params"]}
        self.assertIn(id(mace_child.node_embedding.linear.weight), wd0_ptrs)
        self.assertIn(id(mace_child.interactions[0].skip_tp.weight), wd0_ptrs)
        self.assertNotIn(id(mace_child.products[0].symmetric_contractions.contractions[0].weights_max), wd0_ptrs)

        rec_mace = run_end_to_end_saft_training(
            mace_child, "mace", crystals_12, supported_z, method="saft_anchor", epochs=2, batch_size=8, lr=5e-3, probe_count=16
        )
        self.assertEqual(rec_mace["bitwise_unequal_absent_scalars"], 0)
        with tempfile.TemporaryDirectory() as td:
            p_sf = Path(td) / "demo_parent.safetensors"
            c_sf = Path(td) / "demo_child.safetensors"
            p_state = {k: v.numpy() for k, v in export_canonical_state_dict(mace_parent).items() if k != "atomic_numbers"}
            c_state = {k: v.numpy() for k, v in export_canonical_state_dict(mace_child).items() if k != "atomic_numbers"}
            self.assertIn("atomic_energies_fn.atomic_energies", c_state)
            self.assertNotIn("atomic_energies_fn.delta", c_state)
            _write_safetensors(p_sf, p_state)
            _write_safetensors(c_sf, c_state)
            skip_shapes = {
                "interactions.0.skip_tp.weight": [(8, 10, 8)],
                "interactions.1.skip_tp.weight": [(8, 10, 8)] * 4,
            }
            specs_16, globals_2 = mace_safetensors_view_specs(c_sf, num_species=10, skip_tp_path_shapes=skip_shapes)
            bit_audit = verify_safetensors_absent_bit_identity(
                c_sf, p_sf, absent_indices=rec_mace["absent_row_indices"], species_tensor_axes=specs_16, global_scalar_keys=globals_2
            )
            self.assertEqual(bit_audit["bitwise_unequal_numerator"], 0)

            # Verify unsafe pickle checkpoint is refused before torch.load execution
            bad_ckpt = Path(td) / "malicious.pt"
            with zipfile.ZipFile(bad_ckpt, "w") as zf:
                zf.writestr("archive/data.pkl", b"cos\nsystem\n(S'never_run'\ntR.")
            with self.assertRaises(Refusal) as ctx_bad:
                safe_load_parent_checkpoint(bad_ckpt, allow_trusted_architecture_globals=True)
            self.assertNotIn("None", str(ctx_bad.exception))

            # Verify valid state-dict & module loading paths (and refusal without trust flag on numpy/nested archives)
            state_ckpt = Path(td) / "chgnet_like_state.pt"
            torch.save({"model": {"weights": torch.ones(3, dtype=torch.float32)}}, state_ckpt)
            with unittest.mock.patch.dict(
                sys.modules,
                {"chgnet": SimpleNamespace(), "chgnet.model": SimpleNamespace(CHGNet=SimpleNamespace(from_dict=lambda d: copy.deepcopy(mace_parent)))},
            ):
                loaded_chg = safe_load_parent_checkpoint(state_ckpt, architecture="chgnet", allow_trusted_architecture_globals=False)
                self.assertIsInstance(loaded_chg, torch.nn.Module)

            numpy_ckpt = Path(td) / "sevennet_like_numpy.pt"
            torch.save({"model_state_dict": {}, "arr": np.arange(3, dtype=np.float32)}, numpy_ckpt)
            with self.assertRaises(Refusal):
                safe_load_parent_checkpoint(numpy_ckpt, architecture="sevennet", allow_trusted_architecture_globals=False)
            with unittest.mock.patch.dict(
                sys.modules,
                {"sevenn": SimpleNamespace(), "sevenn.util": SimpleNamespace(model_from_checkpoint=lambda p: (copy.deepcopy(mace_parent), {}))},
            ):
                loaded_sev = safe_load_parent_checkpoint(numpy_ckpt, architecture="sevennet", allow_trusted_architecture_globals=True)
                self.assertIsInstance(loaded_sev, torch.nn.Module)

            # Verify nested archives (`refused_nested_serialization`) are rejected unless allow_uninspected_nested_archive=True
            nested_ckpt = Path(td) / "nested_mace.model"
            with zipfile.ZipFile(nested_ckpt, "w") as zf:
                zf.writestr("archive/data.pkl", pickle.dumps({"a": 1}, protocol=4))
                zf.writestr("archive/inner.pt", b"opaque")
            with self.assertRaises(Refusal):
                safe_load_parent_checkpoint(nested_ckpt, allow_trusted_architecture_globals=True)

        # Verify force-only liquid water protocol (`energy_weight=0.0` without `REF_energy` labels)
        water_frames = []
        for k in range(8):
            wat = bulk("LiO", "rocksalt", a=3.85)
            wat.numbers[:] = [1 if idx % 2 == 0 else 8 for idx in range(len(wat))]
            wat.positions = wat.positions + rng.normal(0.0, 0.02, size=wat.positions.shape)
            wat.arrays["REF_forces"] = rng.normal(0.0, 0.08, size=(len(wat), 3)).astype(np.float32)
            water_frames.append(wat)
        mace_water = copy.deepcopy(mace_parent)
        rec_water = run_end_to_end_saft_training(
            mace_water,
            "mace",
            water_frames,
            supported_z,
            method="saft_selected",
            epochs=2,
            batch_size=8,
            lr=2e-3,
            probe_count=8,
            energy_weight=0.0,
        )
        self.assertEqual(rec_water["bitwise_unequal_absent_scalars"], 0)

        # Verify MACE naive baseline refits active E0 by least squares and zeros absent E0
        mace_naive = copy.deepcopy(mace_parent)
        rec_naive = run_end_to_end_saft_training(
            mace_naive, "mace", crystals_12, supported_z, method="naive", epochs=1, batch_size=8, lr=0.0
        )
        e0_after = mace_naive.atomic_energies_fn.atomic_energies.detach().numpy()
        self.assertTrue(np.all(e0_after[rec_naive["absent_row_indices"]] == 0.0))
        self.assertEqual(rec_naive["e0_fit_rank"], 5)

        # Verify additional grid methods (`lora`, `lpft`, `saft_ns`, `replay`, `adamw_001`) execute cleanly
        for m_extra in ("adamw_001", "lora", "lpft", "saft_ns", "replay"):
            m_copy = copy.deepcopy(mace_parent)
            rec_ex = run_end_to_end_saft_training(
                m_copy,
                "mace",
                crystals_12[:8],
                supported_z,
                replay_structures=crystals_12[8:] if m_extra == "replay" else None,
                method=m_extra,
                epochs=2,
                batch_size=8,
                lr=2e-3,
                probe_count=8,
            )
            self.assertEqual(len(rec_ex["epoch_losses"]), 2)
            if m_extra == "saft_ns":
                self.assertEqual(rec_ex["bitwise_unequal_absent_scalars"], 0)

        # Verify non-monotone SevenNet type_map (`H -> 8, Al -> 1, Li -> 6, ...`), PresentDelta reference locking,
        # fixed 8-probe steps on a 12-frame (8 + 4 trailing batch) run, and amsgrad=False
        class _SevenOneHotLinear(torch.nn.Module):
            def __init__(self, n_sp: int, c: int):
                super().__init__()
                self.instructions = [SimpleNamespace(i_in=0, has_weight=True)]
                self.weight = torch.nn.Parameter(torch.randn(n_sp * c, dtype=torch.float32) * 0.1)
                self._n_sp = n_sp
                self._c = c

            def weight_view_for_instruction(self, i: int):
                return self.weight.view(self._n_sp, self._c)

        class _SelfConnTP(torch.nn.Module):
            def __init__(self, n_sp: int, c: int):
                super().__init__()
                self.instructions = [SimpleNamespace(has_weight=True)]
                self.weight = torch.nn.Parameter(torch.randn(c * n_sp * c, dtype=torch.float32) * 0.05)
                self._n_sp = n_sp
                self._c = c

            def weight_view_for_instruction(self, i: int):
                return self.weight.view(self._c, self._n_sp, self._c)

        class SelfConnectionIntro(torch.nn.Module):
            def __init__(self, n_sp: int, c: int):
                super().__init__()
                self.fc_tensor_product = _SelfConnTP(n_sp, c)

        class _MockSevenNetNonMonotone(torch.nn.Module):
            def __init__(self):
                super().__init__()
                # Non-monotone mapping mimicking SevenNet-0 (Z order != row order!)
                self.type_map = {1: 8, 3: 6, 8: 4, 13: 1, 17: 9, 25: 3, 27: 0, 28: 7, 11: 2, 35: 5}
                n_sp, c = 10, 6
                self.onehot_to_feature_x = torch.nn.Module()
                self.onehot_to_feature_x.linear = _SevenOneHotLinear(n_sp, c)
                self.self_conn = SelfConnectionIntro(n_sp, c)
                self.reduce_hidden_to_energy = torch.nn.Linear(c, 1, bias=False)
                self.rescale_atomic_energy = torch.nn.Module()
                self.rescale_atomic_energy.shift = torch.nn.Parameter(torch.linspace(-6.0, -1.0, n_sp, dtype=torch.float32), requires_grad=False)
                self.rescale_atomic_energy.scale = torch.nn.Parameter(torch.ones(n_sp, dtype=torch.float32), requires_grad=False)
                self._n_sp = n_sp
                self._c = c

            def forward_structures(self, atoms_list: list, z_to_idx: dict[int, int], device: str = "cpu"):
                emb = self.onehot_to_feature_x.linear.weight_view_for_instruction(0)
                sc = self.self_conn.fc_tensor_product.weight_view_for_instruction(0)
                energies, forces = [], []
                for at in atoms_list:
                    pos = torch.tensor(at.positions, dtype=torch.float32, device=device, requires_grad=True)
                    rows = torch.tensor([z_to_idx[int(z)] for z in at.numbers], dtype=torch.long, device=device)
                    diff = pos.unsqueeze(1) - pos.unsqueeze(0)
                    dist2 = (diff * diff).sum(dim=-1) + torch.eye(len(at), device=device) * 1e6
                    env = torch.exp(-0.25 * dist2).sum(dim=1, keepdim=True)
                    h = emb.index_select(0, rows) * env
                    sc_atom = sc.index_select(1, rows).permute(1, 0, 2)
                    h2 = h + 0.1 * torch.bmm(h.unsqueeze(1), sc_atom).squeeze(1)
                    e_tot = self.rescale_atomic_energy.shift.index_select(0, rows).sum() + self.reduce_hidden_to_energy(torch.tanh(h2)).sum()
                    f_at = -torch.autograd.grad(e_tot, pos, create_graph=self.training)[0]
                    energies.append(e_tot)
                    forces.append(f_at)
                return torch.stack(energies), torch.cat(forces, dim=0)

        sev_parent = _MockSevenNetNonMonotone()
        sev_child = copy.deepcopy(sev_parent)
        rmap = extract_species_row_map(sev_child, "sevennet")
        self.assertEqual(rmap[1], 8)
        self.assertEqual(rmap[13], 1)
        self.assertEqual(rmap[3], 6)
        rec_sev = run_end_to_end_saft_training(
            sev_child, "sevennet", crystals_12, method="saft_anchor", epochs=3, batch_size=8, lr=1e-2, probe_count=16
        )
        self.assertFalse(rec_sev["amsgrad"])
        self.assertEqual(set(rec_sev["active_row_indices"]), {6, 4, 3, 0, 7})
        self.assertEqual(set(rec_sev["absent_row_indices"]), {8, 1, 9, 2, 5})
        self.assertEqual(rec_sev["bitwise_unequal_absent_scalars"], 0)
        sev_canon = export_canonical_state_dict(sev_child)
        p_emb = sev_parent.onehot_to_feature_x.linear.weight_view_for_instruction(0).detach().numpy()
        c_emb = sev_canon["onehot_to_feature_x.linear.weight"].reshape(10, 6).numpy()
        # Trained non-monotone rows updated; absent non-monotone rows bitwise identical!
        self.assertGreater(float(np.max(np.abs(c_emb[[6, 4, 3, 0, 7]] - p_emb[[6, 4, 3, 0, 7]]))), 1e-5)
        self.assertTrue(np.array_equal(c_emb[[8, 1, 9, 2, 5]].view(np.uint32), p_emb[[8, 1, 9, 2, 5]].view(np.uint32)))
        p_sh = sev_parent.rescale_atomic_energy.shift.detach().numpy()
        c_sh = sev_canon["rescale_atomic_energy.shift"].numpy()
        self.assertGreater(float(np.max(np.abs(c_sh[[6, 4, 3, 0, 7]] - p_sh[[6, 4, 3, 0, 7]]))), 1e-4)
        self.assertTrue(np.array_equal(c_sh[[8, 1, 9, 2, 5]].view(np.uint32), p_sh[[8, 1, 9, 2, 5]].view(np.uint32)))

        # Verify PresentDelta preserves IEEE 754 negative zero (-0.0) on absent species, freezes pre-existing trainable
        # reference parameters, keeps SevenNet species_scale locked, and EquivariantNullspaceProjection recognizes mp0b3 alias
        from saft.anchoring import PresentDelta
        from saft.architectures import EquivariantNullspaceProjection
        neg_zero_ref = torch.tensor([-0.0, 1.5, -0.0, -2.5], dtype=torch.float32)
        pd_mod = PresentDelta(neg_zero_ref, [1, 3], 0, [0.25, -0.5])
        pd_out = pd_mod(neg_zero_ref).detach().numpy().view(np.uint32)
        self.assertEqual(int(pd_out[0]), 0x80000000)
        self.assertEqual(int(pd_out[2]), 0x80000000)

        sev_neg = _MockSevenNetNonMonotone()
        sev_neg.rescale_atomic_energy.shift = torch.nn.Parameter(
            torch.tensor([-0.0 if i in {8, 1, 9, 2, 5} else -3.0 for i in range(10)], dtype=torch.float32),
            requires_grad=True,
        )
        sev_neg.rescale_atomic_energy.scale = torch.nn.Parameter(
            torch.tensor([-0.0 if i in {8, 1, 9, 2, 5} else 1.0 for i in range(10)], dtype=torch.float32),
            requires_grad=True,
        )
        rec_neg = run_end_to_end_saft_training(
            sev_neg, "sevennet", crystals_12, method="saft_anchor", epochs=2, batch_size=8, lr=1e-2, probe_count=8
        )
        self.assertEqual(rec_neg["bitwise_unequal_absent_scalars"], 0)
        neg_canon = export_canonical_state_dict(sev_neg)
        for k_chk in ("rescale_atomic_energy.shift", "rescale_atomic_energy.scale"):
            bits = neg_canon[k_chk].numpy().view(np.uint32)
            for abs_r in (8, 1, 9, 2, 5):
                self.assertEqual(int(bits[abs_r]), 0x80000000)

        proj_alias = EquivariantNullspaceProjection(copy.deepcopy(mace_parent), "mp0b3")
        proj_canon = EquivariantNullspaceProjection(copy.deepcopy(mace_parent), "mace")
        self.assertEqual(set(proj_alias.layers.keys()), set(proj_canon.layers.keys()))
        self.assertEqual(proj_alias.locked, proj_canon.locked)

        # Verify LoRA injection safely skips externally weighted equivariant TensorProduct modules (internal_weights=False)
        from run_saft_finetune import _inject_frozen_base_lora, _instantiate_loaded_parent_model
        from unittest import mock

        class _ExternalWeightConvTP(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.internal_weights = False
                self.instructions = [SimpleNamespace(has_weight=True, path_shape=(6, 6, 6))]
                self.weight = torch.nn.Parameter(torch.empty(0, dtype=torch.float32), requires_grad=False)

            def weight_view_for_instruction(self, i: int):
                raise RuntimeError("Weights must be provided when the TensorProduct does not have internal_weights")

        mace_with_ext_tp = copy.deepcopy(mace_parent)
        mace_with_ext_tp.conv_tp = _ExternalWeightConvTP()
        adapted_lora = _inject_frozen_base_lora(mace_with_ext_tp, "mp0b3", rank=4)
        self.assertNotIn("conv_tp", adapted_lora)
        self.assertGreater(len(adapted_lora), 0)

        # Verify SevenNet and CHGNet checkpoint instantiation never re-open disk files via a secondary torch.load
        fake_sev_ckpt = {"model_state_dict": {}, "config": {"version": "0.10.4"}}
        fake_chgnet_cls = SimpleNamespace(
            from_dict=lambda d: torch.nn.Linear(2, 1),
            from_file=lambda p: (_ for _ in ()).throw(AssertionError("Secondary CHGNet.from_file is forbidden")),
        )
        fake_sevenn_util = SimpleNamespace(
            model_from_checkpoint=lambda obj: (
                torch.nn.Linear(2, 1) if isinstance(obj, dict) else (_ for _ in ()).throw(AssertionError("Path reload forbidden")),
                obj.get("config"),
            )
        )
        with mock.patch("torch.load", side_effect=AssertionError("Secondary torch.load is forbidden")):
            with mock.patch.dict(
                sys.modules,
                {
                    "chgnet": SimpleNamespace(model=SimpleNamespace(CHGNet=fake_chgnet_cls)),
                    "chgnet.model": SimpleNamespace(CHGNet=fake_chgnet_cls),
                    "sevenn": SimpleNamespace(util=fake_sevenn_util),
                    "sevenn.util": fake_sevenn_util,
                },
            ):
                with self.assertRaises(ValueError):
                    _instantiate_loaded_parent_model({"not_model": 1}, Path("dummy.pt"), "chgnet", "cpu")
                inst_chg = _instantiate_loaded_parent_model({"model": {"ok": 1}}, Path("dummy_chg.pt"), "chgnet", "cpu")
                self.assertIsInstance(inst_chg, torch.nn.Module)
                inst_mod = _instantiate_loaded_parent_model(fake_sev_ckpt, Path("dummy_sev.pt"), "sevennet", "cpu")
                self.assertIsInstance(inst_mod, torch.nn.Module)

        # Verify export_canonical_state_dict never mutates live parametrized models (PresentDelta & MatrixLoRA)
        e_pre, f_pre = sev_child.forward_structures(crystals_12[:2], rmap, device="cpu")
        sev_canon_a = export_canonical_state_dict(sev_child)
        sev_canon_b = export_canonical_state_dict(sev_child)
        e_post, f_post = sev_child.forward_structures(crystals_12[:2], rmap, device="cpu")
        self.assertTrue(torch.equal(e_pre, e_post))
        self.assertTrue(torch.equal(f_pre, f_post))
        self.assertEqual(set(sev_canon_a.keys()), set(sev_canon_b.keys()))
        for k_sd in sev_canon_a:
            self.assertNotIn("parametrizations.", k_sd)
            self.assertTrue(torch.equal(sev_canon_a[k_sd], sev_canon_b[k_sd]))

        lora_model = copy.deepcopy(mace_parent)
        _inject_frozen_base_lora(lora_model, "mace", rank=4)
        z_to_idx_demo = {z: idx for idx, z in enumerate(supported_z)}
        le_pre, lf_pre = lora_model.forward_structures(crystals_12[:2], z_to_idx_demo, device="cpu")
        lora_sd_a = export_canonical_state_dict(lora_model)
        lora_sd_b = export_canonical_state_dict(lora_model)
        le_post, lf_post = lora_model.forward_structures(crystals_12[:2], z_to_idx_demo, device="cpu")
        self.assertTrue(torch.equal(le_pre, le_post))
        self.assertTrue(torch.equal(lf_pre, lf_post))
        for k_sd in lora_sd_a:
            self.assertNotIn("parametrizations.", k_sd)
            self.assertTrue(torch.equal(lora_sd_a[k_sd], lora_sd_b[k_sd]))

        # Verify demo training seed reproducibility across arbitrary intervening global RNG calls
        demo_r1 = run_demo_training(seed=17, epochs=3, probe_count=16)
        _ = torch.randn(127)
        _ = np.random.normal(size=127)
        demo_r2 = run_demo_training(seed=17, epochs=3, probe_count=16)
        self.assertEqual(demo_r1["epoch_losses"], demo_r2["epoch_losses"])

        # Verify 15 force-bearing MACE views vs 16 full views, mandatory Gamma free-energy check, and deterministic 1 M NaCl box
        self.assertEqual(len(list(mace_force_bearing_species_views(mace_parent))), 15)
        self.assertEqual(len(list(mace_species_views(mace_parent, include_e0=True))), 16)
        with self.assertRaises(ValueError):
            bose_einstein_vibrational_helmholtz_mev_atom(np.ones((4, 6), dtype=np.float64), n_primitive_atoms=2)
        with self.assertRaises(ValueError):
            bose_einstein_vibrational_helmholtz_mev_atom(
                np.ones((4, 6), dtype=np.float64),
                n_primitive_atoms=2,
                gamma_frequencies_thz=np.array([-0.05, 3.0, 4.0, 0.0, 0.0, 0.0]),
                gamma_eigenvectors=np.eye(6),
                primitive_masses=np.array([7.0, 35.45]),
            )
        box_a = build_initial_nacl_box(seed=20261128)
        box_b = build_initial_nacl_box(seed=20261128)
        self.assertEqual(len(box_a), 328)
        self.assertAlmostEqual(float(box_a.cell.lengths()[0]), 14.9197, places=4)
        self.assertTrue(np.array_equal(box_a.positions, box_b.positions))
        self.assertEqual(box_a.get_chemical_symbols().count("Na"), 2)
        self.assertEqual(box_a.get_chemical_symbols().count("Cl"), 2)
        self.assertEqual(box_a.get_chemical_symbols().count("O"), 108)
        md_default = run_langevin_nacl_md(None, _ZeroForceCalc(), total_steps=4, equilibration_steps=2, save_interval=2, seed=0)
        self.assertFalse(md_default["thermal_aborted"])

        # Verify unstratified priors (Gaussian, kernel-width, Student-t), CHGNet/SevenNet slice swaps, paired bootstrap CIs, and Phonopy crystal runner
        rng_p = np.random.default_rng(42)
        unstrat_groups = []
        for g_idx in range(4):
            w0_grp = rng_p.normal(0.0, 0.20 * (1.0 + 0.15 * g_idx), size=4096).astype(np.float32)
            _, w_e1 = next(coupled_zero_grad_trajectories(np.abs(w0_grp), [462], lr=1e-4, decay=5e-7, amsgrad=True))
            unstrat_groups.append(np.copysign(w_e1, w0_grp).astype(np.float32))
        unstrat = fit_unstratified_priors_dose(unstrat_groups, lr=1e-4, decay=5e-7, amsgrad=True)
        for pk in ("gaussian", "kernel_width", "student_t"):
            self.assertEqual(unstrat[pk]["status"], "IDENTIFIED")
            self.assertAlmostEqual(unstrat[pk]["best"]["steps"], 462, delta=60)

        class _MockCHGNet(torch.nn.Module):
            def __init__(self, fill_v: float):
                super().__init__()
                self.atom_embedding = torch.nn.Module()
                self.atom_embedding.embedding = torch.nn.Embedding(94, 64)
                with torch.no_grad():
                    self.atom_embedding.embedding.weight.fill_(fill_v)

        chg_rx, chg_dn = _MockCHGNet(1.0), _MockCHGNet(2.0)
        chgnet_transplant_slices(chg_rx, chg_dn, absent_indices=[0, 5, 93])
        self.assertTrue(torch.all(chg_rx.atom_embedding.embedding.weight[0] == 2.0))
        self.assertTrue(torch.all(chg_rx.atom_embedding.embedding.weight[2] == 1.0))

        boot_f = paired_bootstrap_ci(np.array([4.0, 9.0, 16.0, 25.0]), np.array([1.0, 4.0, 9.0, 16.0]), weights=np.array([3, 3, 6, 6]), metric="rmse", n_draws=1000)
        self.assertIsNotNone(boot_f["ci95"])
        self.assertTrue(boot_f["ci95_excludes_zero"])
        boot_c = paired_bootstrap_ci(np.array([0.2, 0.3, 0.5, 0.6]), np.array([0.1, 0.1, 0.2, 0.2]), cluster_ids=["m1", "m1", "m2", "m3"], metric="mean", n_draws=2000)
        self.assertEqual(boot_c["resampling_units"], 3)

        class _EinsteinSpringCalc(Calculator):
            implemented_properties = ["energy", "forces"]
            def __init__(self, ref_pos: np.ndarray, k_ev_a2: float = 4.0):
                super().__init__()
                self.ref_pos = np.array(ref_pos, dtype=np.float64)
                self.k = k_ev_a2
            def calculate(self, atoms=None, properties=("energy", "forces"), system_changes=all_changes):
                super().calculate(atoms, properties, system_changes)
                disp = self.atoms.positions - self.ref_pos
                disp -= disp.mean(axis=0, keepdims=True)
                self.results["energy"] = 0.5 * self.k * float(np.sum(disp**2))
                self.results["forces"] = -self.k * disp

        uc_si = bulk("Si", "diamond", a=5.43)
        sc_si = uc_si.repeat((2, 2, 2))
        import importlib.util as _ilu, types as _types
        if _ilu.find_spec("phonopy") is not None:
            ph_res = evaluate_phonopy_supercell_crystal(
                uc_si, _EinsteinSpringCalc(sc_si.positions), supercell_matrix=np.diag([2, 2, 2]), mesh=(4, 4, 4)
            )
        else:
            class _StubPhonopyAtoms:
                def __init__(self, symbols, cell, scaled_positions=None, positions=None):
                    self.symbols = list(symbols)
                    self.cell = np.asarray(cell, dtype=np.float64)
                    if positions is not None:
                        self.positions = np.asarray(positions, dtype=np.float64)
                    else:
                        self.positions = np.asarray(scaled_positions, dtype=np.float64) @ self.cell
                    self.masses = np.full(len(self.symbols), 28.0855, dtype=np.float64)

            class _StubPhonopy:
                def __init__(self, unitcell, supercell_matrix, primitive_matrix="auto"):
                    self.unitcell = unitcell
                    self.supercell_matrix = np.asarray(supercell_matrix, dtype=int)
                    self.primitive_matrix = primitive_matrix
                    self.primitive = unitcell
                    self.supercells_with_displacements = []
                    self.forces = None
                    self._mesh = [4, 4, 4]

                def generate_displacements(self, distance=0.01):
                    p_pos = sc_si.positions.copy()
                    p_pos[0, 0] += float(distance)
                    self.supercells_with_displacements = [
                        _StubPhonopyAtoms(sc_si.get_chemical_symbols(), sc_si.cell.array, positions=p_pos)
                    ]

                def produce_force_constants(self):
                    assert self.forces is not None and self.forces.shape == (1, len(sc_si), 3)
                    assert np.allclose(self.forces.mean(axis=1), 0.0, atol=1e-12)

                def run_mesh(self, mesh, is_mesh_symmetry=False):
                    self._mesh = list(mesh)

                def get_mesh_dict(self):
                    nq = int(np.prod(self._mesh))
                    nb = 3 * len(self.primitive.symbols)
                    freqs = np.full((nq, nb), 6.5, dtype=np.float64)
                    return {"frequencies": freqs}

                def run_qpoints(self, qpoints, with_eigenvectors=True):
                    pass

                def get_qpoints_dict(self):
                    nb = 3 * len(self.primitive.symbols)
                    gf = np.array([0.0, 0.0, 0.0] + [6.5] * (nb - 3), dtype=np.float64)
                    vecs = np.zeros((nb, nb), dtype=np.complex128)
                    n_at = len(self.primitive.symbols)
                    for cart in range(3):
                        v = np.zeros(nb, dtype=np.float64)
                        v[cart::3] = 1.0 / np.sqrt(n_at)
                        vecs[:, cart] = v
                    for m in range(3, nb):
                        vecs[m, m] = 1.0
                    return {"frequencies": [gf], "eigenvectors": [vecs]}

            _ph_mod = _types.ModuleType("phonopy")
            _ph_mod.Phonopy = _StubPhonopy
            _ph_st = _types.ModuleType("phonopy.structure")
            _ph_at = _types.ModuleType("phonopy.structure.atoms")
            _ph_at.PhonopyAtoms = _StubPhonopyAtoms
            with unittest.mock.patch.dict(
                sys.modules, {"phonopy": _ph_mod, "phonopy.structure": _ph_st, "phonopy.structure.atoms": _ph_at}
            ):
                ph_res = evaluate_phonopy_supercell_crystal(
                    uc_si, _EinsteinSpringCalc(sc_si.positions), supercell_matrix=np.diag([2, 2, 2]), mesh=(4, 4, 4)
                )
        self.assertEqual(ph_res["n_qpoints"], 64)
        self.assertFalse(ph_res["unstable"])
        self.assertIsNotNone(ph_res["helmholtz_free_energy_300K_meV_atom"])


if __name__ == "__main__":
    unittest.main()
