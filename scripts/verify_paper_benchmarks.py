#!/usr/bin/env python3
"""Verify archived benchmark statistics, cryptographic SHA-256 digests, and minimax rankings across all 26 benchmark JSON files on CPU."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
ROOT = SCRIPTS_DIR.parent
for _p in (str(ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from run_saft_finetune import build_benchmark_run_grid  # noqa: E402
from saft.inverse_recovery import QUANTILE_GRID, fit_stratified_gennorm_from_quantiles  # noqa: E402
from saft.static_checkpoint import classify_weights_only_globals  # noqa: E402


def _select_minimax_lazy(candidates: dict[str, dict[str, float]], axes: tuple[str, ...]) -> dict:
    try:
        from saft.anchoring import select_single_setting_minimax

        return select_single_setting_minimax(candidates, axes=axes)
    except ImportError:
        axis_mins = {ax: min(float(candidates[c][ax]) for c in candidates) for ax in axes}
        scored = {
            name: {
                "max_ratio": max(float(m[ax]) / axis_mins[ax] for ax in axes),
                "mean_ratio": sum(float(m[ax]) / axis_mins[ax] for ax in axes) / float(len(axes)),
                "ratios": {ax: float(m[ax]) / axis_mins[ax] for ax in axes},
            }
            for name, m in candidates.items()
        }
        winner = min(scored, key=lambda k: (scored[k]["max_ratio"], scored[k]["mean_ratio"], k))
        return {
            "winner_method": winner,
            "winner_max_ratio": scored[winner]["max_ratio"],
            "winner_mean_ratio": scored[winner]["mean_ratio"],
            "candidates": scored,
        }


BENCH = ROOT / "benchmarks"

BENCHMARK_SHA256_MANIFEST: dict[str, str] = {
    "community_checkpoint_forensics.json": "412e1083009a88a02333bc8c483e241861145d63b4056ef9390de2302a22704d",
    "ecosystem_census_393.json": "5741390884f8a862198f1c86bcc313062644ae4cd532f16a592dc9310c7be5c9",
    "inorganic_pareto_134runs.json": "efc59fa70d16e5abe4cfa38cba2e2546b6187791e1f97e02664d53bcea32d4af",
    "mace_functional_product_bit_identity.json": "8ed40893ef353e924e1a94278983e34503341b0af88a8dec6cc7f32ed6445576",
    "mace_subnormal_weight_collisions.json": "832cc49351cfa5e9015a8fe3f6f7629dcdd0f07d8341d50cfc0d74ef83c11846",
    "mace_two_mode_transplantation.json": "29e34e2cb6905985f9a6905a63397755572e067a97e3946c8c05bd373d6d4c02",
    "minimax_selection_provenance.json": "6a77c738c8f118d4f8c4e9de8cdf86fea498583659590cb8ed79ef370143644d",
    "nonmace_forward_decay.json": "86c20cfc63ee51281da481ebe86e949bab470c5b8dea16c59a2ad4b746ee45a1",
    "nonmace_two_mode_transplantation.json": "6fbc419e6acd2d3b199fb5ed4d264fa6108115a6a1bc798fd60f07b063359358",
    "organic_pareto_32runs.json": "42b3270ffbc5306d2681df82540cae02b9d14885533b35eba52673ed23f7bcd1",
    "paired_functional_label_shift_5852.json": "068b26237d319ab7d56083bce173d370e8d76db975e9bf1a22ffcf1be37afbc0",
    "physical_benchmarks_coverage.json": "6b194fed0fc820a70f845b5842943fb8adf92d281eaeb70daef8b6a0b4646258",
    "physical_observables_summary.json": "cf7dd44874f5aa64b182837fd6238b60cb1abd660e61714d173df7a2d2b31d72",
    "public_checkpoint_forensics.json": "6197c53cb3c720eb5d9bd61ddca2d22d71a10644ef34cb37e73dc4049bb90049",
    "saft_bitwise_slice_identity.json": "38e45b3e835efb547fbf0fb2343f6afa69dc5fb6604d9b7577f2e2c69b0f56b5",
    "saft_three_factor_ablation.json": "683d7b455f40cbf0079000762927edfd1df86e23ecdb926156ecf80a8db9ffa3",
    "sevennet_blind_transfer_15runs.json": "38a2761d776f9e39670400ba7265fc71f956013e9c211fde28802e50b2f500f2",
    "sevennet_sse65_rate_panel.json": "cf689c9c0f46d70f1942257f9c4ddd60feb0fb178cd7cb8c52883cbec95e864e",
    "sevennet_subnormal_weight_collisions.json": "82c10b35b99a8d2a731e460aaef119535a0453e0702af077439ad1ef22bb4698",
    "single_setting_minimax_selection.json": "525f3ffa4390e9c824ac1e47ade06e69231ce1319c87362ada1459e169d60f7f",
    "solid_electrolyte_cineb_35paths.json": "65b82551845cbc0ef4d03e0b6f0defea189a3bac7b8fa52f5e0817d0007c5e0e",
    "solid_electrolyte_paired_barriers.json": "20785d52e5792b062d891a68ce62c090b523d6cddedcddf82711afaa0dd9454e",
    "spice_torsion_2seed_summary.json": "45b732a82ea3b9bf7b87ab2f3a6a6da9e68269e20cc1d109df6f1c66517dd1aa",
    "torsion_fp32_vs_fp64_precision.json": "205591b8c4d84b4e7e4688b0e3b34ad179d5a06c09f15005a392f4c92f71a4e9",
    "training_walltime_memory_overhead.json": "f1ea90d19f793228af0350aea29f891b60fde84d7f05f46bcdb6f4ea36c176e9",
    "upstream_mace_default_schedule.json": "2206b8f30382667483b52894fb2e166d599bca9b602f3c0ea24e895e1e8d64b8",
}


class Checker:
    def __init__(self) -> None:
        self.count = 0
        self.loaded: set[str] = set()

    def load(self, name: str):
        fp = BENCH / name
        raw_bytes = fp.read_bytes()
        expected_sha = BENCHMARK_SHA256_MANIFEST.get(name)
        actual_sha = hashlib.sha256(raw_bytes).hexdigest()
        self.check(expected_sha is not None and actual_sha == expected_sha, f"SHA-256 integrity verified for {name}")
        self.check(b"\r\n" not in raw_bytes, f"LF-normalized raw bytes verified for {name}")
        self.loaded.add(name)
        return json.loads(raw_bytes.decode("utf-8"))

    def check(self, cond: bool, label: str = "") -> None:
        if not cond:
            raise AssertionError(f"Assertion failed: {label}")
        self.count += 1

    def check_close(self, actual: float, expected: float, tol: float = 1e-4, label: str = "") -> None:
        if not math.isclose(actual, expected, rel_tol=0.0, abs_tol=tol):
            raise AssertionError(f"{label}: actual={actual} != expected={expected} (tol={tol})")
        self.count += 1


def _rdf_peak_below_4a(rdf_obj: dict) -> tuple[float, float]:
    r_arr = np.asarray(rdf_obj["r_A"], dtype=float)
    g_arr = np.asarray(rdf_obj["g_r"], dtype=float)
    mask = r_arr < 4.0
    idx = int(np.argmax(g_arr[mask]))
    return float(r_arr[mask][idx]), float(g_arr[mask][idx])


def _qcell_ion_stats(qjob: dict, ion_z: int) -> tuple[float, float]:
    matches = [
        m
        for m in qjob["metrics"]
        if m.get("group") == "ion" and m.get("ion_Z") == ion_z and m.get("water_bin") == ["all", "all"]
    ]
    if len(matches) != 1 or int(matches[0]["frames"]) != 128:
        raise AssertionError(f"Expected 128-cluster QCell ion summary for Z={ion_z}, got {matches}")
    return float(matches[0]["MAE_eV_A"]), float(matches[0]["RMSE_eV_A"])


def main() -> None:
    ck = Checker()

    grid = build_benchmark_run_grid()
    ck.check(len(grid["inorganic_134_runs"]) == 134 and len(grid["organic_32_runs"]) == 32, "Reference fine-tuning driver specifies exact 134 + 32 run configurations")

    # 1. Public checkpoint census & pair forensics
    c1 = ck.load("ecosystem_census_393.json")
    ck.check(c1["unique_checkpoint_blobs"] == 393, "393 unique checkpoint files")
    ck.check(c1["unique_non_mace_checkpoint_blobs"] == 158, "158 assigned non-MACE checkpoint files")
    ck.check(c1["ecosystem_counts"]["Unassigned"] == 1, "1 unassigned archive")
    ck.check(c1["format_counts"]["torch_pickle_zip"] == 349, "349 pickle ZIPs")
    ck.check(c1["format_counts"]["torchscript_zip"] == 44, "44 TorchScript ZIPs")
    ck.check(c1["framework_measurements"]["safetensors_observed"] == 0, "0 safetensors")

    parsed_pkl = [r for r in c1["records"] if r["static_status"] == "parsed" and r["format"] == "torch_pickle_zip"]
    ck.check(len(parsed_pkl) == 132, "132 symbolically parsed ordinary pickle ZIPs")
    recomp_pass = 0
    recomp_nondef = 0
    by_eco_pass: dict[str, int] = {}
    by_eco_nondef: dict[str, int] = {}
    for rec in parsed_pkl:
        cls = classify_weights_only_globals(rec.get("pickle_globals", []))
        eco = rec["ecosystem"]
        if cls["within_default_allowlist"]:
            recomp_pass += 1
            by_eco_pass[eco] = by_eco_pass.get(eco, 0) + 1
        else:
            recomp_nondef += 1
            by_eco_nondef[eco] = by_eco_nondef.get(eco, 0) + 1
    ck.check(recomp_pass == 124 and recomp_nondef == 8, f"Recomputed weights_only 124/8 (got {recomp_pass}/{recomp_nondef})")
    for eco, fm in c1["framework_measurements"]["frameworks"].items():
        lc = fm["load_class"]
        ck.check(
            by_eco_pass.get(eco, 0) == lc.get("parsed_pickle_recorded_globals_within_default_allowlist", 0)
            and by_eco_nondef.get(eco, 0) == lc.get("parsed_pickle_has_nondefault_global", 0),
            f"Per-ecosystem weights_only parity for {eco}",
        )
    lic_sum = c1["license_classification_summary"]
    ck.check(
        lic_sum["named_license_identifiers"] == 343
        and lic_sum["spdx_noassertion"] == 4
        and lic_sum["generic_other"] == 1
        and lic_sum["missing_license_metadata"] == 45
        and sum(v for k, v in lic_sum.items() if k != "total_unique_checkpoints") == 393,
        "Exact 343 / 4 / 1 / 45 registry license metadata breakdown verified across 393 unique checkpoints",
    )
    ck.check(
        all(
            len(r.get("sources", [])) == len({json.dumps(s, sort_keys=True) for s in r.get("sources", [])})
            for r in c1["records"]
        ),
        "Zero duplicate source entries across all 393 census records",
    )

    pf = ck.load("public_checkpoint_forensics.json")
    ck.check(pf["mattersim_public_candidate_pair"]["fine_tune_absent_physical_columns_byte_identical_to_parent"] == 90, "MatterSim 90/90")
    ws2 = pf["chgnet_ws2_public_pair"]
    ck.check(ws2["shared_named_tensor_count"] - ws2["same_named_tensor_value_count"] == 25, "CHGNet WS2 25 modified shared tensors")

    comm_ev = ck.load("community_checkpoint_forensics.json")["reconstructed_community_parent_child_evaluations"]
    ck.check(comm_ev["matpes_r2scan_omat_ft"]["all_products_subnormal_scalars"] == 3843, "MatPES 3,843 subnormals")
    ck.check_close(comm_ev["omat0_small_parent"]["pbe_ood_evaluation"]["mixed1000"]["force_mae_eV_A"], 0.1795, label="OMAT-0 small parent mixed1000")
    ck.check_close(comm_ev["community_AlTiCrMoW_child"]["pbe_ood_evaluation"]["mixed1000"]["force_mae_eV_A"], 4.1188, label="Community AlTiCrMoW mixed1000")

    # 2. Paired PBE vs r2SCAN functional label shift (with exact 5,852 structure IDs) & MACE/non-MACE two-mode transplantations
    fls = ck.load("paired_functional_label_shift_5852.json")
    ck.check(sum(v["frames"] for v in fls["summary"].values()) == 5852, "5,852 paired DFT frames")
    exp_split_counts = {"train": 3692, "valid": 410, "heldout": 150, "metals300": 300, "halides300": 300, "mixed1000": 1000}
    ck.check(
        {k: len(v) for k, v in fls["split_structure_ids"].items()} == exp_split_counts,
        "Exact 5,852 structure-ID split provenance verified across all 6 inorganic partitions",
    )
    pref_cnt = fls["upstream_sources"]["frame_id_prefix_counts"]
    ck.check(
        pref_cnt["matpes_trajectory_frames"] == 4277
        and pref_cnt["materials_project_mp_frames"] == 1575
        and pref_cnt["total_unique_paired_geometries"] == 5852,
        "Exact 4,277 MatPES 2DIRECT MD + 1,575 Materials Project crystal paired frame provenance verified",
    )

    fprod = ck.load("mace_functional_product_bit_identity.json")
    ck.check(fprod["mace_symmetric_contraction_order"]["weights.0"] == 2 and fprod["mace_symmetric_contraction_order"]["weights.1"] == 1, "MACE descending correlation order verified")
    ck.check(len(fprod["rows"]) == 10, "2 seeds x 5 epochs = 10 functional product rows")
    for row in fprod["rows"]:
        ck.check(row["totals"]["absent"]["n"] == 1225728 and row["totals"]["absent"]["unequal_bits"] == 0, "0/1,225,728 absent scalar diff")

    m2 = ck.load("mace_two_mode_transplantation.json")
    m2_meas = m2["transplant_measurements"]
    distinct_cases = {m["case"] for m in m2_meas}
    expected_splits = {"halides300", "heldout", "metals300", "mixed1000"}
    observed_pairs = [(m["case"], m["split"]) for m in m2_meas]
    expected_pairs = {(c, sp) for c in distinct_cases for sp in expected_splits}
    ck.check(len(distinct_cases) == 40, "40 distinct MACE run-dose cases")
    ck.check(
        len(observed_pairs) == 160 and len(set(observed_pairs)) == 160 and set(observed_pairs) == expected_pairs,
        "Exact 40 x 4 = 160 unique (case, split) MACE five-configuration transplant cells without duplicates or omissions",
    )
    for m_rec in m2_meas:
        rmse_roles = m_rec["statistics"]["group_results"]["all"]["rmse"]
        ck.check(
            all(rk in rmse_roles for rk in ("parent", "child", "child_restored", "wd0", "wd0_corrupted")),
            f"All 5 slice-transplant configurations present on {m_rec['case']}:{m_rec['split']}",
        )

    nm2 = ck.load("nonmace_two_mode_transplantation.json")
    ck.check(len(nm2["rows"]) == 444, "Exact 444 non-MACE two-mode transplant evaluation rows")
    ar_ctrl = {(r["functional"], r["split"]): r for r in nm2["chgnet_atomic_reference_refit_control"]["splits"]}
    ck.check(len(ar_ctrl) == 10, "Exact 10 CHGNet AtomRef refit control splits")
    pbe_mix_ar = ar_ctrl[("pbe", "mixed1000")]["energy_MAE_eV_atom"]
    ck.check_close(pbe_mix_ar["parent_reference"], 0.337900, tol=1e-6, label="CHGNet AtomRef parent mixed1000")
    ck.check_close(pbe_mix_ar["official_full_refit"], 3.464780, tol=1e-6, label="CHGNet AtomRef full refit mixed1000")
    ck.check_close(pbe_mix_ar["absent_preserved_refit"], 0.787844, tol=1e-6, label="CHGNet AtomRef absent-preserved mixed1000")

    # All 8 Table S5 rows (Mode I, Mode II, and background interaction Delta_int at PBE seed 0 epoch 75)
    m2_s0_e75 = {m["split"]: m["statistics"]["group_results"]["all"]["rmse"] for m in m2_meas if m["case"] == "eval_fp32_mp0b3_pbe_naive_s0_e75"}
    for sp_s5, exp_m1, exp_m2_v, exp_int in (
        ("heldout", 0.0000, -0.2097, -2.87e-8),
        ("metals300", 0.5736, -0.0051, -7.69e-6),
        ("halides300", 0.1180, 0.0251, 4.78e-6),
        ("mixed1000", 0.5745, 0.1560, 4.12e-6),
    ):
        rm = m2_s0_e75[sp_s5]
        m1_v = rm["child"] - rm["child_restored"]
        m2_v = rm["child_restored"] - rm["parent"]
        int_v = m1_v - (rm["wd0_corrupted"] - rm["wd0"])
        ck.check_close(round(m1_v, 4), exp_m1, tol=1e-6, label=f"Table S5 MACE {sp_s5} Mode I")
        ck.check_close(round(m2_v, 4), exp_m2_v, tol=1e-6, label=f"Table S5 MACE {sp_s5} Mode II")
        ck.check_close(int_v, exp_int, tol=1e-7, label=f"Table S5 MACE {sp_s5} Delta_int")
    nm2_s0_e75 = {
        (r["architecture"], r["split"]): r["statistics"]["groups"]["all"]["rmse"]
        for r in nm2["rows"]
        if r.get("functional") == "pbe" and r.get("seed") == 0 and r.get("epoch") == 75 and "coupled" in r.get("trajectory", "")
    }
    for arch_s5, sp_s5, exp_m1, exp_m2_v, exp_int in (
        ("chgnet", "metals300", 1.2824, 0.0050, 0.0403),
        ("chgnet", "halides300", 3.6022, -0.0036, 0.1889),
        ("chgnet", "mixed1000", 14.6946, -0.0037, 0.2249),
        ("sevennet", "mixed1000", 1.4131, -0.0067, 0.0057),
    ):
        rm = nm2_s0_e75[(arch_s5, sp_s5)]
        m1_v = rm["child"] - rm["child_restored"]
        m2_v = rm["child_restored"] - rm["parent"]
        int_v = m1_v - (rm["wd0_corrupted"] - rm["wd0"])
        ck.check_close(round(m1_v, 4), exp_m1, tol=1e-6, label=f"Table S5 {arch_s5} {sp_s5} Mode I")
        ck.check_close(round(m2_v, 4), exp_m2_v, tol=1e-6, label=f"Table S5 {arch_s5} {sp_s5} Mode II")
        ck.check_close(round(int_v, 4), exp_int, tol=1e-6, label=f"Table S5 {arch_s5} {sp_s5} Delta_int")

    nmf = ck.load("nonmace_forward_decay.json")
    ck.check(
        nmf["complete"] is True and nmf["measured_real_doses"] == 40 and len(nmf["rows"]) == 40 and nmf["terminal_premise_violation_real_doses"] == 0,
        "40 non-MACE forward decay rows",
    )
    chg_decay = [r for r in nmf["rows"] if r["architecture"] == "chgnet"]
    sev_decay = [r for r in nmf["rows"] if r["architecture"].startswith("sevennet")]
    ck.check(len(chg_decay) == 20 and len(sev_decay) == 20, "20 CHGNet + 20 SevenNet forward-decay doses")
    ck.check(
        all(
            r["float32_ordered_recurrence"]["coordinates"] == 5696
            and r["float64_reference"]["coordinates"] == 5696
            and r["all_step_zero_data_gradient_verified"] is True
            for r in chg_decay
        ),
        "CHGNet 5,696 absent embedding coordinates verified across all 20 doses",
    )
    ck.check(
        all(
            r["float32_ordered_recurrence"]["coordinates"] == 10752
            and r["float64_reference"]["coordinates"] == 10752
            and r["all_step_zero_data_gradient_verified"] is True
            for r in sev_decay
        ),
        "SevenNet-0 10,752 absent embedding coordinates verified across all 20 doses",
    )

    # 3. Mode I FP32 subnormal progression, per-tensor subnormal breakdown, MACE blind dose estimation & recovery
    tc = ck.load("mace_subnormal_weight_collisions.json")
    s0_sub = {
        c["epoch"]: c["classes"]["subnormal"]["coordinates"]
        for c in tc["cells"]
        if c["trajectory"] == "fp32_mp0b3_pbe_naive_s0"
    }
    ck.check(s0_sub[15] == 25123 and s0_sub[45] == 611535 and s0_sub[75] == 839112, "MACE subnormal trajectory")
    ck.check_close(100.0 * s0_sub[15] / 1225728, 2.0496, tol=1e-3, label="e15 subnormal % (2.05%)")
    ck.check_close(100.0 * s0_sub[75] / 1225728, 68.4583, tol=1e-3, label="e75 subnormal % (68.46%)")
    pt_by_ep = {d["epoch"]: d["tensors"] for d in tc["per_tensor_subnormal_breakdown"]}
    ck.check(set(pt_by_ep.keys()) == {1, 5, 15, 45, 75}, "Per-tensor subnormal breakdown archived across all 5 epochs")
    ck.check(sum(v["subnormal_nonzero"] for v in pt_by_ep[75].values()) == 839112, "Per-tensor epoch-75 subnormals sum to 839,112")

    dose_by_ep = {d["epoch"]: d for d in tc["mace_mp0b3_blind_dose_profiles"]}
    ck.check(
        [dose_by_ep[ep]["estimates"]["stratified_gennorm"] for ep in (1, 5, 15, 45, 75)] == [850, 2694, 7184, 21367, 18747],
        "MACE-MP-0b3 5-epoch stratified Generalized Gaussian blind step estimates",
    )
    ck.check(
        [dose_by_ep[1]["estimates"][k] for k in ("center_gaussian", "student_t", "core_width")] == [2696, 11605, 14750],
        "MACE-MP-0b3 epoch-1 unstratified prior failures (2,696 / 11,605 / 14,750 steps)",
    )
    unpre = {d["epoch"]: d for d in tc["unpretrained_random_init_dose_controls"]}
    ck.check(unpre[1]["estimates"]["center_gaussian"] == 460 and unpre[5]["estimates"]["core_width"] == 2312, "Unpretrained random-init dose controls verified")

    m_rec_idx = {(r["epoch"], r["split"], r["role"]): r["rmse_eV_A"] for r in tc["mace_mp0b3_blind_recovery_force_evaluations"]}
    for (ep_r, role_r), exp_v in (
        ((1, "child"), 0.3997),
        ((1, "gaussian"), 0.5795),
        ((1, "student_t"), 8.1857),
        ((1, "core_width"), 14.9323),
        ((1, "stratified_gennorm"), 0.3824),
        ((45, "child"), 1.0735),
        ((45, "stratified_gennorm"), 0.5188),
        ((45, "known_steps"), 0.5200),
        ((75, "child"), 1.1133),
        ((75, "stratified_gennorm"), 0.7689),
        ((75, "known_steps"), 0.5380),
    ):
        ck.check_close(round(m_rec_idx[(ep_r, "mixed1000", role_r)], 4), exp_v, tol=1e-4, label=f"MACE blind recovery e{ep_r} {role_r}")

    up_m = ck.load("upstream_mace_default_schedule.json")
    ck.check(up_m["fp32_mp0b3_pbe_native_s0"]["e75"]["official_val_selected_subnormals"]["product_absent_subnormal"] == 90680, "e21 val-best 90,680 subnormals")

    # 4. SevenNet-0 subnormal collisions (including epoch-45 678 sign flips on both seeds) & 15-run blind coordinate recovery
    sev_tc = ck.load("sevennet_subnormal_weight_collisions.json")
    for traj_s in ("fp32_sevennet_pbe_coupled_s0", "fp32_sevennet_pbe_coupled_s1", "fp32_sevennet_r2scan_coupled_s0", "fp32_sevennet_r2scan_coupled_s1"):
        by_ep_s = {c["epoch"]: c for c in sev_tc["cells"] if c["trajectory"] == traj_s}
        ck.check(by_ep_s[45]["classes"]["subnormal"]["coordinates"] == 707, f"{traj_s} e45=707 subnormals")
        ck.check(by_ep_s[45]["classes"]["subnormal"]["nonzero_sign_reversals"] == 678, f"{traj_s} e45=678 sign flips")
        ck.check(by_ep_s[75]["classes"]["subnormal"]["coordinates"] == 4810, f"{traj_s} e75=4810 subnormals")
        ck.check(by_ep_s[75]["classes"]["subnormal"]["nonzero_sign_reversals"] == 4767, f"{traj_s} e75=4767 sign flips")

    sev_tr = ck.load("sevennet_blind_transfer_15runs.json")
    ck.check(sev_tr["required_fixed_cases"] == 15 and sev_tr["protocol_frozen_prior_to_evaluation"] is True, "15 fixed transfer runs")
    pbe_s0_mix = sev_tr["pbe_s0_e045_baseline_comparison"]["mixed1000"]
    ck.check_close(pbe_s0_mix["role_force_rmse_eV_A"]["blind_coordinate"], 0.37988, tol=1e-4, label="PBE s0 e45 blind coordinate RMSE")
    ck.check_close(pbe_s0_mix["role_force_rmse_eV_A"]["masked_blind"], 1.39444, tol=1e-4, label="PBE s0 e45 masked blind RMSE")
    ck.check_close(
        pbe_s0_mix["paired_contrasts"]["blind_coordinate_minus_masked_blind"]["rmse"]["estimate"],
        -1.01456,
        tol=1e-4,
        label="PBE s0 e45 delta RMSE",
    )
    ks_idx = {(r["epoch"], r["split"]): r["force_RMSE"] for r in sev_tr["known_step_coordinate_force_ablation"]}
    ck.check_close(round(ks_idx[(45, "mixed1000")]["bisection_all"], 5), 0.38654, tol=1e-6, label="SevenNet e45 known-step bisection RMSE 0.38654")
    ck.check_close(round(ks_idx[(75, "mixed1000")]["bisection_all"], 5), 0.46017, tol=1e-6, label="SevenNet e75 known-step bisection RMSE 0.46017")
    e45_expected = {
        "fp32_sevennet_pbe_coupled_s1_e045": -1.02739,
        "fp32_sevennet_r2scan_coupled_s0_e045": -1.09998,
        "fp32_sevennet_r2scan_coupled_s1_e045": -1.10288,
    }
    cases_by_id = {c["id"]: c for c in sev_tr["cases"]}
    for cid, exp_d in e45_expected.items():
        got_d = cases_by_id[cid]["splits"]["mixed1000"]["paired_blind_coordinate_minus"]["masked_blind"]["all"]["rmse"]["difference"]
        ck.check_close(got_d, exp_d, tol=1e-4, label=cid)
    term_e75 = [c for c in sev_tr["cases"] if c["epoch"] == 75 and c["status"] == "UNIDENTIFIABLE"]
    ck.check(len(term_e75) == 3, "3/15 e75 UNIDENTIFIABLE")
    q84 = sev_tr["pbe_s0_e045_84row_quantiles_and_bisection"]
    ck.check(
        np.allclose(np.asarray(q84["quantile_grid_probabilities"], dtype=np.float64), QUANTILE_GRID, atol=1e-12)
        and len(q84["strata_84_rows"]) == 84
        and sum(r["eligible"] for r in q84["strata_84_rows"]) == 44
        and all(
            len(r["observed_abs_quantiles_p05_to_p95"]) == 11
            and (r["observed_abs_quantiles_p05_to_p95"][0] >= float(np.finfo(np.float32).tiny)) == r["eligible"]
            for r in q84["strata_84_rows"]
        )
        and len(q84["bisection_8rounds_diagnostics"]["rounds"]) == 8
        and q84["bisection_8rounds_diagnostics"]["normal_coordinates_recovered_inside_40_censored_rows"] == 4628,
        "SevenNet-0 e45 11-point quantile grid, 84-row 5th-percentile screening (44/84), and 8-round bisection (4,628 normal coordinates in censored rows) verified",
    )
    elig_q44 = np.asarray(
        [r["observed_abs_quantiles_p05_to_p95"] for r in q84["strata_84_rows"] if r["eligible"]],
        dtype=np.float64,
    )
    recomp_sev_e45 = fit_stratified_gennorm_from_quantiles(elig_q44, lr=1e-4, decay=5e-7, amsgrad=False)
    ck.check(
        recomp_sev_e45["status"] == "IDENTIFIED"
        and recomp_sev_e45["best"]["steps"] == 20014
        and q84["estimated_blind_steps"] == 20014,
        "Recomputed SevenNet-0 e45 44-row stratified Generalized Gaussian optimum step count (20,014 steps)",
    )

    # 5. Single-setting minimax selection & 35-snapshot SAFT bitwise identity
    sel = ck.load("single_setting_minimax_selection.json")
    sel_meta = sel["meta"]
    ck.check(
        sel_meta.get("downstream_labels_used_for_selection") is False
        and sel_meta.get("heldout150_used_for_selection") is False,
        "Explicit zero downstream and zero test-split selection leakage in single_setting_minimax_selection.json",
    )
    axes_4 = tuple(sel_meta["axes"])
    l2sp_cands = {c["method"]: c["metrics"] for c in sel["winners"]["l2sp"]["ranked_candidates"]}
    saft_cands = {c["method"]: c["metrics"] for c in sel["winners"]["saft"]["ranked_candidates"]}
    ck.check(len(l2sp_cands) == 4 and len(saft_cands) == 7, "4 L2-SP and 7 SAFT candidates ranked")
    mm_l2 = _select_minimax_lazy(l2sp_cands, axes=axes_4)
    mm_saft = _select_minimax_lazy(saft_cands, axes=axes_4)
    ck.check(mm_l2["winner_method"] == "l2sp_a0001" and sel["winners"]["l2sp"]["winner_method"] == "l2sp_a0001", "Recomputed L2-SP minimax winner")
    ck.check(mm_saft["winner_method"] == "saft_anchor_l1" and sel["winners"]["saft"]["winner_method"] == "saft_anchor_l1", "Recomputed SAFT minimax winner")
    ck.check_close(mm_l2["winner_max_ratio"], 1.055499, tol=1e-5, label="Recomputed l2sp max_ratio")
    ck.check_close(mm_saft["winner_max_ratio"], 1.070481, tol=1e-5, label="Recomputed saft max_ratio")

    sel_prov = ck.load("minimax_selection_provenance.json")
    ck.check(
        sel_prov.get("downstream_labels_used_for_selection") is False
        and sel_prov.get("heldout150_used_for_selection") is False
        and sel_prov.get("transferred_e75_checkpoints_count") == 34
        and sel_prov.get("transferred_e15_organic_checkpoints_count") == 8,
        "Provenance covers 34 epoch-75 and 8 epoch-15 organic transferred checkpoints",
    )

    sid = ck.load("saft_bitwise_slice_identity.json")
    ck.check(sid["complete"] is True and sid["verified_snapshots"] == 35 and len(sid["rows"]) == 35, "35 verified SAFT snapshots")
    row_abs_sum = 0
    row_glob_sum = 0
    row_diff_sum = 0
    for srow in sid["rows"]:
        ck.check(len(srow["views"]) == 18 and srow["checked_scalar_denominator"] == 8117846, f"18 views / 8,117,846 scalars on {srow['tag']}:e{srow['epoch']}")
        for v in srow["views"]:
            row_diff_sum += int(v["bitwise_unequal_numerator"])
            if v["category"] == "fixed_reference_scale_shift":
                row_glob_sum += int(v["checked_scalar_denominator"])
            else:
                row_abs_sum += int(v["checked_scalar_denominator"])
    ck.check(row_abs_sum == 284124540 and sid["absent_species_scalar_denominator"] == 284124540, "284,124,540 absent species scalars summed across 35x16 views")
    ck.check(row_glob_sum == 70 and sid["global_scale_shift_scalars"] == 70, "70 global scale_shift scalars summed across 35x2 views")
    ck.check(row_diff_sum == 0 and sid["bitwise_unequal_numerator"] == 0 and sid["checked_scalar_denominator"] == 284124610, "0 / 284,124,610 total checked scalars")

    # 6. 134 inorganic Pareto runs, 32 organic Pareto runs, & SAFT three-factor ablation
    hp = ck.load("inorganic_pareto_134runs.json")
    ck.check(hp["measured_count"] == 134 and len(hp["rows"]) == 134 and hp["error_count"] == 0 and hp["selection_uses_heldout150"] is False, "134 inorganic Pareto runs")
    grid_inorg_tuples = {
        (r["architecture"], r["functional"], r["method"], r["seed"], r["epoch"], r["weight_decay"])
        for r in grid["inorganic_134_runs"]
    }
    arch_inorg_tuples = {
        (r["architecture"], r["functional"], r["method"], r["seed"], r["epoch"], r["weight_decay"])
        for r in hp["rows"]
    }
    ck.check(
        len(grid_inorg_tuples) == 134 and grid_inorg_tuples == arch_inorg_tuples,
        "Exact 134-tuple set parity (including weight_decay) between driver grid and inorganic_pareto_134runs.json",
    )
    mace_water_arch = [r for r in m2["fp32_mace_runs"] if "waterpbe" in r["tag"]]
    sev_water_arch = [r for r in m2["fp32_nonmace_runs"] if "water_pbe" in r["tag"]]
    ck.check(
        all(r["amsgrad"] is (r["architecture"] == "mp0b3") for r in grid["inorganic_134_runs"])
        and all(r["amsgrad"] is True for r in grid["organic_32_runs"])
        and len(grid["water_20_snapshots"]) == 20
        and all(
            r["energy_weight"] == 0.0
            and r["batch_size"] == 8
            and r["amsgrad"] is (r["architecture"] == "mpa0")
            for r in grid["water_20_snapshots"]
        )
        and len(mace_water_arch) == 6
        and all(r["graph_batch"] == 8 and r["train"] == 1000 for r in mace_water_arch)
        and len(sev_water_arch) == 6
        and all(r["completed_epochs"] == 60 and r["optimizer_steps"] == 7500 for r in sev_water_arch),
        "Architecture-specific AMSGrad and force-only batch-8 (125 steps/epoch, 7,500 steps at e60) water protocol parity verified",
    )
    ck.check(all(bool(f.get("seed_means")) for f in hp["fronts"]), "Zero empty Pareto-front blocks in inorganic_pareto_134runs.json")
    rep6k = hp["mptrj_replay_pool_6000"]
    ck.check(
        rep6k["selected_frames_count"] == 6000
        and len(rep6k["ordered_frames_material_frame_sha256"]) == 6000
        and len({row[0] for row in rep6k["ordered_frames_material_frame_sha256"]}) == 6000
        and rep6k["maximum_atoms_per_frame"] == 128
        and rep6k["excluded_target_benchmark_structures"] == 5852
        and rep6k["pool_extxyz_sha256"] == "bea8cbcbbd5b7b44faccee842fb16145980a95cdf4dc8b9c207ba595b1ad0731",
        "Deterministic 6,000-frame MPtrj external replay pool manifest (6,000 distinct materials, <=128 atoms, SHA-256 verified)",
    )
    idx = {(r["architecture"], r["functional"], r["method"], r["seed"], r["epoch"]): r["metrics"] for r in hp["rows"]}
    for arch in ("mp0b3", "chgnet", "sevennet"):
        for seed in (0, 1):
            for metric in ("ID_force_MAE_eV_A", "ID_energy_MAE_eV_atom", "absent_force_MAE_eV_A", "mixed_force_MAE_eV_A"):
                v_saft = idx[(arch, "r2scan", "saft_selected", seed, 75)][metric]
                v_wd0 = idx[(arch, "r2scan", "wd0", seed, 75)][metric]
                v_l2 = idx[(arch, "r2scan", "l2sp_selected", seed, 75)][metric]
                ck.check(v_saft < v_wd0 and v_saft < v_l2, f"r2SCAN e75 {arch} s{seed} {metric}")

    org = ck.load("organic_pareto_32runs.json")
    ck.check(
        org["complete"] is True
        and len(org["rows"]) == 32
        and org["protocol"]["organic_splits_used_for_hyperparameter_selection"] is False,
        "32 organic Pareto runs",
    )
    grid_org_tuples = {
        (r["architecture"], r["functional"], r["method"], r["seed"], r["epoch"], r["weight_decay"])
        for r in grid["organic_32_runs"]
    }
    arch_org_tuples = {
        (r["architecture"], r["functional"], r["method"], r["seed"], r["epoch"], r["weight_decay"])
        for r in org["rows"]
    }
    ck.check(
        len(grid_org_tuples) == 32 and grid_org_tuples == arch_org_tuples,
        "Exact 32-tuple set parity (including weight_decay) between driver grid and organic_pareto_32runs.json",
    )
    oidx = {(r["functional"], r["method"], r["seed"], r["epoch"]): r["metrics"] for r in org["rows"]}
    ck.check_close(oidx[("spice", "naive", 0, 75)]["absent_force_MAE_eV_A"], 0.5001, tol=1e-4, label="SPICE naive")
    ck.check_close(oidx[("spice", "wd0", 0, 75)]["absent_force_MAE_eV_A"], 0.6210, tol=1e-4, label="SPICE wd0")
    ck.check_close(oidx[("spice", "l2sp_selected", 0, 75)]["absent_force_MAE_eV_A"], 0.6351, tol=1e-4, label="SPICE L2-SP")
    ck.check_close(oidx[("spice", "saft_selected", 0, 75)]["absent_force_MAE_eV_A"], 0.0406, tol=1e-4, label="SPICE SAFT")
    ck.check_close(
        oidx[("spice", "l2sp_selected", 0, 75)]["absent_force_MAE_eV_A"] / oidx[("spice", "saft_selected", 0, 75)]["absent_force_MAE_eV_A"],
        15.6542,
        tol=1e-3,
        label="SPICE e75 s0 L2-SP / SAFT 15.7-fold ratio",
    )
    sp_ds = org["datasets"]["spice"]
    ani_ds = org["datasets"]["ani"]["frame_split_manifest"]
    ck.check(
        sum(int(m["n_frames"]) for m in sp_ds["molecule_split_manifest"] if m["split"] == "train") == 1576
        and sum(int(m["n_frames"]) for m in sp_ds["molecule_split_manifest"] if m["split"] == "holdout") == 400
        and all(bool(m.get("upstream_hdf5_group")) for m in sp_ds["molecule_split_manifest"])
        and len(sp_ds["mixed_1000_frame_manifest"]["ordered_group_conformer_smiles"]) == 1000
        and len(ani_ds["train_1576"]) == 1576
        and len(ani_ds["valid_400"]) == 400
        and len(ani_ds["mixed_1000"]) == 1000,
        "Complete SPICE (1,576 + 400 + 1,000) and ANI-2x (1,576 + 400 + 1,000) molecular frame manifests verified",
    )

    ab = ck.load("saft_three_factor_ablation.json")
    ck.check_close(ab["organic_spice_saft_noprobe"]["s0"]["e75"]["spice_absent_force_mae_eV_A"], 0.0501, tol=1e-4, label="SPICE saft_noprobe")
    ck.check(ab["organic_spice_saft_noprobe"]["s0"]["e75_torsion"]["mol_above_1_kcal"] == 3, "SPICE saft_noprobe 3/112")

    # 7. Exhaustive physical observables across Table 2 and Tables S11 to S15 (exact 118 reported evaluations)
    coverage_table = ck.load("physical_benchmarks_coverage.json")
    cov_rows = coverage_table["coverage"]
    recomp_num_fail = sum(int(r.get("failed_numeric_checks", 0)) for r in cov_rows)
    recomp_exec_fail = sum(int(r.get("failed_execution_cases", 0)) for r in cov_rows)
    recomp_missing = sum(int(r.get("missing_cases", 0)) for r in cov_rows)
    ck.check(
        coverage_table["complete"] is True
        and coverage_table["verified_jobs_count"] == 118
        and len(cov_rows) == 118
        and coverage_table["numeric_failures"] == 0
        and recomp_num_fail == 0
        and recomp_exec_fail == 0
        and recomp_missing == 0
        and all(int(r["completed_raw_cases"]) == int(r["expected_cases"]) and int(r["expected_cases"]) > 0 for r in cov_rows),
        "Exact 118 reported physical benchmark evaluations verified with complete coverage",
    )
    cov = {c["job"]: c for c in cov_rows}
    ck.check(
        all(
            r["helmholtz_abs_error_meV_atom_n_defined"] == r["helmholtz_model_minus_DFT_meV_atom_n_defined"]
            for r in cov_rows
            if r["task"] == "phonon"
        ),
        "Exact 19/19 harmonic phonon runs have matching absolute and signed Helmholtz defined crystal counts",
    )

    observables = ck.load("physical_observables_summary.json")
    ph_obs = observables["phonon_19_runs_and_common_intersections"]
    ck.check(ph_obs["mp0b3_parent_independent_free_energy_defined"] == 162, "162 MACE-MP-0b3 parent free-energy crystals")
    ck.check(len(ph_obs["runs_19"]) == 19, "19 harmonic phonon runs (3,800 crystal evaluations)")
    ck.check(len(ph_obs["phonon_200_crystal_manifest"]) == 200, "Exact 200 PhononDB reference crystal manifest")
    for job_ph, exp_u in (
        ("phys_mp0b3_parent_s0_phonon", 35),
        ("phys_fp32_mp0b3_pbe_naive_s0_e75_phonon", 116),
        ("phys_fp32_mp0b3_pbe_wd0_s0_e75_phonon", 36),
        ("phys_mp0b3_pbe_l2sp_selected_s0_e75_phonon", 36),
        ("phys_mp0b3_pbe_saft_selected_s0_e75_phonon", 27),
        ("phys_sevennet_parent_s0_phonon", 69),
        ("phys_fp32_sevennet_pbe_coupled_s0_e75_phonon", 196),
        ("phys_fp32_sevennet_pbe_wd0_s0_e75_phonon", 68),
        ("phys_sevennet_pbe_l2sp_selected_s0_e75_phonon", 63),
        ("phys_sevennet_pbe_saft_selected_s0_e75_phonon", 72),
        ("phys_chgnet_parent_s0_phonon", 121),
        ("phys_fp32_chgnet_pbe_coupled_s0_e75_phonon", 198),
        ("phys_fp32_chgnet_pbe_wd0_s0_e75_phonon", 139),
        ("phys_chgnet_pbe_l2sp_selected_s0_e75_phonon", 142),
        ("phys_chgnet_pbe_saft_selected_s0_e75_phonon", 137),
    ):
        ck.check(cov[job_ph]["unstable_cases"] == exp_u and ph_obs["runs_19"][job_ph]["unstable_cases"] == exp_u, f"{job_ph} {exp_u}/200")
    c66 = ph_obs["mace_mp0b3_5method_common66"]
    ck.check(c66["n_common_crystals"] == 66, "n=66 five-method MACE-MP-0b3 common phonon intersection")
    for job_ph, exp_f66 in (
        ("phys_mp0b3_parent_s0_phonon", 3.3357),
        ("phys_fp32_mp0b3_pbe_naive_s0_e75_phonon", 87.1925),
        ("phys_fp32_mp0b3_pbe_wd0_s0_e75_phonon", 4.2694),
        ("phys_mp0b3_pbe_l2sp_selected_s0_e75_phonon", 4.2845),
        ("phys_mp0b3_pbe_saft_selected_s0_e75_phonon", 3.0232),
    ):
        ck.check_close(c66["mean_helmholtz_abs_error_meV_atom"][job_ph], exp_f66, tol=1e-4, label=f"n=66 F_vib {job_ph}")

    paired_ph_16 = {r["child_job"]: r for r in ph_obs["paired_parent_vs_child_free_energy_subsets_16"]}
    ck.check(len(paired_ph_16) == 16, "All 16 paired parent-vs-child free-energy subsets archived for Table S11")
    for c_job, exp_n, exp_p_mae, exp_c_mae in (
        ("phys_fp32_mp0b3_pbe_naive_s0_e75_phonon", 69, 3.3016, 86.2681),
        ("phys_mp0b3_pbe_saft_selected_s0_e75_phonon", 159, 5.3225, 4.8256),
        ("phys_fp32_sevennet_pbe_coupled_s0_e75_phonon", 4, 4.9670, 120.6703),
        ("phys_sevennet_pbe_saft_selected_s0_e75_phonon", 114, 6.9499, 12.1532),
        ("phys_chgnet_pbe_saft_selected_s0_e75_phonon", 49, 15.6429, 8.9325),
    ):
        pr = paired_ph_16[c_job]
        ck.check(pr["n_common_stable_crystals"] == exp_n and len(pr["common_mp_ids"]) == exp_n, f"{c_job} common n={exp_n}")
        ck.check_close(round(pr["parent_helmholtz_MAE_meV_atom"], 4), exp_p_mae, tol=1e-4, label=f"{c_job} parent F_vib")
        ck.check_close(round(pr["child_helmholtz_MAE_meV_atom"], 4), exp_c_mae, tol=1e-4, label=f"{c_job} child F_vib")

    # All 15/15 frozen SSE all65 conditions (Table 2 & Table S12)
    sse_p = ck.load("solid_electrolyte_paired_barriers.json")
    ck.check(
        len(sse_p["conditions"]) == 15
        and all(int(c["valid_paths"]) == 65 and len(c["cases"]) == 65 for c in sse_p["conditions"]),
        "Exact 15 frozen 65-path SSE conditions with complete path records",
    )
    p_idx = {(r["child"]["id"], r["baseline"]["method"], sub): r["subsets"][sub]["all_devices"] for r in sse_p["comparisons"] for sub in r["subsets"]}
    for cid_s, fld_s, exp_mae in (
        ("sse_fp32_mp0b3_pbe_naive_s0_e75_neb_sp", "baseline_MAE_eV", 0.0438),
        ("sse_fp32_mp0b3_pbe_naive_s0_e75_neb_sp", "child_MAE_eV", 0.1708),
        ("sse_fp32_mp0b3_pbe_wd0_s0_e75_neb_sp", "child_MAE_eV", 0.0721),
        ("sse_mp0b3_pbe_l2sp_selected_s0_e75_neb_sp", "child_MAE_eV", 0.0725),
        ("sse_mp0b3_pbe_saft_selected_s0_e75_neb_sp", "child_MAE_eV", 0.0579),
        ("sse_fp32_sevennet_pbe_coupled_s0_e75_neb_sp", "baseline_MAE_eV", 0.0393),
        ("sse_fp32_sevennet_pbe_coupled_s0_e75_neb_sp", "child_MAE_eV", 0.2147),
        ("sse_fp32_sevennet_pbe_wd0_s0_e75_neb_sp", "child_MAE_eV", 0.0407),
        ("sse_sevennet_pbe_l2sp_selected_s0_e75_neb_sp", "child_MAE_eV", 0.0399),
        ("sse_sevennet_pbe_saft_selected_s0_e75_neb_sp", "child_MAE_eV", 0.0422),
        ("sse_fp32_chgnet_pbe_coupled_s0_e75_neb_sp", "baseline_MAE_eV", 0.0710),
        ("sse_fp32_chgnet_pbe_coupled_s0_e75_neb_sp", "child_MAE_eV", 0.3212),
        ("sse_fp32_chgnet_pbe_wd0_s0_e75_neb_sp", "child_MAE_eV", 0.0583),
        ("sse_chgnet_pbe_l2sp_selected_s0_e75_neb_sp", "child_MAE_eV", 0.0583),
        ("sse_chgnet_pbe_saft_selected_s0_e75_neb_sp", "child_MAE_eV", 0.0570),
    ):
        ck.check_close(round(float(p_idx[(cid_s, "parent", "all65")][fld_s]), 4), exp_mae, tol=1e-6, label=f"SSE65 {cid_s} {fld_s}")

    sse_rate = ck.load("sevennet_sse65_rate_panel.json")["conditions"]
    ck.check_close(sse_rate["e75_coupled"]["geometric_median_fold_bias_300K"], 191.50, tol=1e-2, label="SevenNet coupled 191.50x rate error")
    ck.check_close(sse_rate["e75_wd0"]["geometric_median_fold_bias_300K"], 2.53, tol=1e-2, label="SevenNet wd0 2.53x CPU verification panel rate error")
    kt_300_ev = 8.617333262e-5 * 300.0
    sse_wd0_cuda_cases = next(c["cases"] for c in sse_p["conditions"] if c.get("condition", {}).get("id") == "sse_fp32_sevennet_pbe_wd0_s0_e75_neb_sp")
    cuda_wd0_fold = float(np.median(np.exp(np.array([float(cs["absolute_barrier_error_eV"]) for cs in sse_wd0_cuda_cases]) / kt_300_ev)))
    ck.check_close(round(cuda_wd0_fold, 2), 2.52, tol=1e-6, label="SevenNet wd0 2.52x CUDA 65-path median rate error")

    # All 15/15 CI-NEB conditions (Table 2 & Table S12) + per-path mutually converged parent vs SAFT recomputation
    cineb_obj = ck.load("solid_electrolyte_cineb_35paths.json")
    cineb_list = cineb_obj["conditions"]
    ck.check(cineb_obj["conditions_count"] == 15 and cineb_obj["measured_conditions"] == 15 and len(cineb_list) == 15, "Exact 15 CI-NEB 35-path conditions")
    cineb = {c["job"]: c for c in cineb_list}
    for job_neb, exp_conv, exp_conv_mae, exp_all_mae in (
        ("phys_mp0b3_parent_s0_neb_relax_sse", 35, 0.0733, 0.0733),
        ("phys_fp32_mp0b3_pbe_naive_s0_e75_neb_relax_sse", 3, 0.1329, 0.1815),
        ("phys_fp32_mp0b3_pbe_wd0_s0_e75_neb_relax_sse", 31, 0.1296, 0.1317),
        ("phys_mp0b3_pbe_l2sp_selected_s0_e75_neb_relax_sse", 31, 0.1277, 0.6197),
        ("phys_mp0b3_pbe_saft_selected_s0_e75_neb_relax_sse", 34, 0.0822, 0.0816),
        ("phys_sevennet_parent_s0_neb_relax_sse", 35, 0.0631, 0.0631),
        ("phys_fp32_sevennet_pbe_coupled_s0_e75_neb_relax_sse", 0, None, 0.2241),
        ("phys_fp32_sevennet_pbe_wd0_s0_e75_neb_relax_sse", 35, 0.0683, 0.0683),
        ("phys_sevennet_pbe_l2sp_selected_s0_e75_neb_relax_sse", 35, 0.0742, 0.0742),
        ("phys_sevennet_pbe_saft_selected_s0_e75_neb_relax_sse", 34, 0.0503, 0.0822),
        ("phys_chgnet_parent_s0_neb_relax_sse", 35, 0.0944, 0.0944),
        ("phys_fp32_chgnet_pbe_coupled_s0_e75_neb_relax_sse", 4, 0.1517, 0.1742),
        ("phys_fp32_chgnet_pbe_wd0_s0_e75_neb_relax_sse", 34, 0.0802, 0.1451),
        ("phys_chgnet_pbe_l2sp_selected_s0_e75_neb_relax_sse", 33, 0.0823, 1.3219),
        ("phys_chgnet_pbe_saft_selected_s0_e75_neb_relax_sse", 32, 0.0669, 0.2554),
    ):
        crec = cineb[job_neb]
        ck.check(crec["strict_converged_paths"] == exp_conv and len(crec["paths"]) == 35, f"CI-NEB {job_neb} {exp_conv}/35")
        recomp_conv = [p["abs_forward_barrier_error_eV"] for p in crec["paths"] if p["strict_converged"]]
        ck.check(len(recomp_conv) == exp_conv, f"Per-path strict_converged count on {job_neb}")
        if exp_conv_mae is None:
            ck.check(crec["converged_forward_barrier_MAE_eV"] is None, f"CI-NEB {job_neb} 0/35 converged MAE None")
        else:
            ck.check_close(round(sum(recomp_conv) / len(recomp_conv), 4), exp_conv_mae, tol=1e-6, label=f"CI-NEB conv MAE {job_neb}")
        recomp_all = sum(p["abs_forward_barrier_error_eV"] for p in crec["paths"]) / 35.0
        ck.check_close(round(recomp_all, 4), exp_all_mae, tol=1e-6, label=f"CI-NEB all35 MAE {job_neb}")

    for arch_neb, p_job_n, s_job_n, exp_mut_n, exp_p_mut, exp_s_mut in (
        ("mp0b3", "phys_mp0b3_parent_s0_neb_relax_sse", "phys_mp0b3_pbe_saft_selected_s0_e75_neb_relax_sse", 34, 0.0738, 0.0822),
        ("sevennet", "phys_sevennet_parent_s0_neb_relax_sse", "phys_sevennet_pbe_saft_selected_s0_e75_neb_relax_sse", 34, 0.0571, 0.0503),
        ("chgnet", "phys_chgnet_parent_s0_neb_relax_sse", "phys_chgnet_pbe_saft_selected_s0_e75_neb_relax_sse", 32, 0.0914, 0.0669),
    ):
        pmap = {p["edge_id"]: p for p in cineb[p_job_n]["paths"]}
        smap = {p["edge_id"]: p for p in cineb[s_job_n]["paths"]}
        mut_eids = [e for e in sorted(pmap) if pmap[e]["strict_converged"] and smap[e]["strict_converged"]]
        ck.check(len(mut_eids) == exp_mut_n, f"CI-NEB {arch_neb} mutually converged {exp_mut_n}/35")
        ck.check_close(round(sum(pmap[e]["abs_forward_barrier_error_eV"] for e in mut_eids) / len(mut_eids), 4), exp_p_mut, tol=1e-6, label=f"CI-NEB {arch_neb} mutual parent MAE")
        ck.check_close(round(sum(smap[e]["abs_forward_barrier_error_eV"] for e in mut_eids) / len(mut_eids), 4), exp_s_mut, tol=1e-6, label=f"CI-NEB {arch_neb} mutual SAFT MAE")

    # All 17/17 torsion runs in matched FP64 and native FP32 (Table 2 & Table S13)
    tor_obs = observables["torsion_17_runs_fp32_and_matched_fp64"]
    ck.check(
        tor_obs["n_scans"] == 115 and tor_obs["n_molecules"] == 112 and tor_obs["required_curves_total"] == 3910 and len(tor_obs["conditions"]) == 17,
        "17 torsion runs x 2 precisions x 115 scans = 3,910 curves across 112 molecules",
    )
    t_conds = tor_obs["conditions"]
    for t_id, exp_fp64_mae, exp_fp64_mol, exp_fp32_mae in (
        ("phys_off23_parent_s0_torsion", 0.2826, 2, 0.2813),
        ("phys_fp32_off23_spice_naive_s0_e15_torsion", 1.4355, 66, 1.4367),
        ("phys_fp32_off23_spice_wd0_s0_e15_torsion", 1.5328, 67, 1.5346),
        ("phys_off23_spice_l2sp_selected_s0_e15_torsion", 1.5547, 68, 1.5564),
        ("phys_off23_spice_saft_selected_s0_e15_torsion", 0.2778, 2, 0.2805),
        ("phys_fp32_off23_spice_naive_s0_e75_torsion", 0.8929, 35, 0.8922),
        ("phys_fp32_off23_spice_wd0_s0_e75_torsion", 0.8687, 36, 0.8687),
        ("phys_off23_spice_l2sp_selected_s0_e75_torsion", 0.9041, 45, 0.9032),
        ("phys_off23_spice_saft_selected_s0_e75_torsion", 0.2717, 2, 0.2736),
        ("phys_fp32_off23_ani_naive_s0_e15_torsion", 0.4835, 9, 0.4834),
        ("phys_fp32_off23_ani_wd0_s0_e15_torsion", 0.4449, 7, 0.4441),
        ("phys_off23_ani_l2sp_selected_s0_e15_torsion", 0.4432, 7, 0.4450),
        ("phys_off23_ani_saft_selected_s0_e15_torsion", 0.5413, 9, 0.5403),
        ("phys_fp32_off23_ani_naive_s0_e75_torsion", 0.9445, 48, 0.9463),
        ("phys_fp32_off23_ani_wd0_s0_e75_torsion", 0.8358, 41, 0.8352),
        ("phys_off23_ani_l2sp_selected_s0_e75_torsion", 0.8256, 38, 0.8256),
        ("phys_off23_ani_saft_selected_s0_e75_torsion", 0.3285, 5, 0.3279),
    ):
        tc_row = t_conds[t_id]
        p_stats = tc_row["matched_precision_panel_summary"]["statistics"]
        ck.check(tc_row["matched_FP64_molecule_statistics"]["above_one"]["count"] == exp_fp64_mol, f"Torsion FP64 {t_id} -> {exp_fp64_mol}/112")
        ck.check_close(round(float(p_stats["FP64"]["barrier_MAE_kcal_mol"]), 4), exp_fp64_mae, tol=1e-6, label=f"Torsion FP64 MAE {t_id}")
        ck.check_close(round(float(p_stats["FP32"]["barrier_MAE_kcal_mol"]), 4), exp_fp32_mae, tol=1e-6, label=f"Torsion FP32 MAE {t_id}")
    ck.check(
        t_conds["phys_off23_parent_s0_torsion"]["FP32_molecule_statistics"]["ambiguous"]["count"] == 63
        and t_conds["phys_off23_parent_s0_torsion"]["matched_FP64_molecule_statistics"]["ambiguous"]["count"] == 1
        and t_conds["phys_off23_spice_saft_selected_s0_e75_torsion"]["matched_FP64_molecule_statistics"]["ambiguous"]["count"] == 0,
        "FP64 re-evaluation cuts ambiguous molecule basins 63/112 -> 1/112 (parent) and -> 0/112 (SAFT)",
    )

    t_sp = ck.load("spice_torsion_2seed_summary.json")["spice_e75_2seed"]
    ck.check(t_sp["naive_e75"]["s0"]["mol_above_1_kcal"] == 35 and t_sp["naive_e75"]["s1"]["mol_above_1_kcal"] == 35, "SPICE naive 35/112 s0 & s1")
    ck.check_close(round(float(t_sp["naive_e75"]["mean_scan_barrier_mae_kcal_mol"]), 4), 0.8957, tol=1e-6, label="SPICE naive 2-seed MAE 0.8957")
    ck.check(t_sp["wd0_e75"]["s0"]["mol_above_1_kcal"] == 36 and t_sp["wd0_e75"]["s1"]["mol_above_1_kcal"] == 37, "SPICE wd0 36/112 s0, 37/112 s1")
    ck.check(t_sp["l2sp_e75"]["s0"]["mol_above_1_kcal"] == 45 and t_sp["l2sp_e75"]["s1"]["mol_above_1_kcal"] == 44, "SPICE L2-SP 45/112 s0, 44/112 s1")
    ck.check(t_sp["saft_anchor_e75"]["s0"]["mol_above_1_kcal"] == 2 and t_sp["saft_anchor_e75"]["s1"]["mol_above_1_kcal"] == 2, "SPICE SAFT 2/112 both seeds")
    ck.check_close(round(float(t_sp["saft_anchor_e75"]["mean_scan_barrier_mae_kcal_mol"]), 4), 0.2734, tol=1e-6, label="SPICE SAFT 2-seed MAE 0.2734")

    t_prec = ck.load("torsion_fp32_vs_fp64_precision.json")
    ck.check(t_prec["parent_off23"]["float32_batch1"]["tied_grid_minima_scans"] == 70, "70/115 FP32 batch1 tied scans")
    ck.check(t_prec["parent_off23"]["float32_batch8"]["tied_grid_minima_scans"] == 64, "64/115 FP32 batch8 tied scans")
    ck.check(t_prec["parent_off23"]["float64_batch1"]["tied_grid_minima_scans"] == 1, "1/115 FP64 batch1 tied scans")
    ck.check(t_prec["parent_off23"]["float64_batch8"]["tied_grid_minima_scans"] == 1, "1/115 FP64 batch8 tied scans")
    ck.check(t_prec["saft_anchor_spice_s0_e75"]["float32_batch1"]["tied_grid_minima_scans"] == 69, "69/115 SAFT FP32 batch1 tied scans")
    ck.check(t_prec["saft_anchor_spice_s0_e75"]["float32_batch8"]["tied_grid_minima_scans"] == 56, "56/115 SAFT FP32 batch8 tied scans")
    ck.check(t_prec["saft_anchor_spice_s0_e75"]["float64_batch1"]["tied_grid_minima_scans"] == 0, "0/115 SAFT FP64 batch1 tied scans")
    ck.check(t_prec["saft_anchor_spice_s0_e75"]["float64_batch8"]["tied_grid_minima_scans"] == 0, "0/115 SAFT FP64 batch8 tied scans")

    # All 16 NaCl 1 M 110,000-step Langevin MD trajectories x 3 RDF pairs = 48 first-shell (r_max, g_max) peaks (Table 2 & Table S14)
    nacl_16 = observables["nacl_1M_langevin_md_16_trajectories"]
    ck.check(len(nacl_16) == 16, "16 NaCl 1 M Langevin MD trajectories (10 seed 0 + 6 seed 1)")
    expected_md_48 = {
        "phys_mpa0_parent_s0_md": ((2.375, 5.269), (3.125, 3.082), (2.725, 3.536)),
        "phys_mpa0_parent_s1_md": ((2.325, 5.151), (3.075, 2.966), (2.675, 3.586)),
        "phys_fp32_mpa0_waterpbe_naive_s0_e60_md": ((2.375, 4.751), (3.025, 2.346), (2.725, 3.599)),
        "phys_fp32_mpa0_waterpbe_naive_s1_e60_md": ((2.375, 4.607), (3.025, 2.350), (2.725, 3.487)),
        "phys_fp32_mpa0_waterpbe_wd0_s0_e60_md": ((2.375, 5.729), (3.175, 2.683), (2.725, 3.524)),
        "phys_mpa0_waterpbe_l2sp_selected_s0_e60_md": ((2.375, 5.668), (3.125, 2.820), (2.725, 3.489)),
        "phys_mpa0_waterpbe_saft_selected_s0_e60_md": ((2.375, 5.753), (3.125, 2.645), (2.725, 3.402)),
        "phys_mpa0_waterpbe_saft_selected_s1_e60_md": ((2.375, 5.483), (3.125, 2.621), (2.725, 3.553)),
        "phys_sevennet_parent_s0_md": ((2.425, 5.144), (3.125, 3.252), (2.725, 3.651)),
        "phys_sevennet_parent_s1_md": ((2.375, 5.327), (3.125, 3.193), (2.725, 3.577)),
        "phys_fp32_sevennet_water_pbe_coupled_s0_e60_md": ((2.375, 3.770), (3.075, 2.552), (2.725, 3.497)),
        "phys_fp32_sevennet_water_pbe_coupled_s1_e60_md": ((2.375, 4.085), (3.075, 2.737), (2.725, 3.595)),
        "phys_fp32_sevennet_water_pbe_wd0_s0_e60_md": ((2.375, 5.489), (3.175, 3.257), (2.725, 3.572)),
        "phys_sevennet_water_pbe_l2sp_selected_s0_e60_md": ((2.375, 5.103), (3.125, 3.409), (2.725, 3.443)),
        "phys_sevennet_water_pbe_saft_selected_s0_e60_md": ((2.425, 5.347), (3.125, 3.317), (2.725, 3.500)),
        "phys_sevennet_water_pbe_saft_selected_s1_e60_md": ((2.375, 5.284), (3.125, 3.446), (2.725, 3.544)),
    }
    ck.check(set(nacl_16.keys()) == set(expected_md_48.keys()), "Exact 16 NaCl MD job IDs match Table S14")
    for j_md, trip in expected_md_48.items():
        md_rec = nacl_16[j_md]
        ck.check(
            md_rec["steps_completed"] == 110000 and md_rec["physical_abort"] is None and md_rec["OH_identity_diagnostics"] == [],
            f"110,000 steps without temperature/contact instability on {j_md}",
        )
        ck.check(set(md_rec["rdf"].keys()) == {"NaO", "ClO", "OO"}, f"NaO, ClO, OO RDFs present on {j_md}")
        for pair_k, (exp_r, exp_g) in zip(("NaO", "ClO", "OO"), trip):
            ck.check(len(md_rec["rdf"][pair_k]["r_A"]) == 110, f"110 radial 0.05 A bins to 5.5 A on {j_md}:{pair_k}")
            r_pk, g_pk = _rdf_peak_below_4a(md_rec["rdf"][pair_k])
            ck.check_close(round(r_pk, 3), exp_r, tol=1e-6, label=f"{j_md} {pair_k} r_max")
            ck.check_close(round(g_pk, 3), exp_g, tol=1e-6, label=f"{j_md} {pair_k} g_max")

    # All 18/18 aqueous_sp 1,125-frame brine runs & all 18/18 QCell 256-cluster single-ion runs (Table S15; zero unmeasured records)
    aq_18 = observables["aqueous_sp_periodic_brines_1125_frames"]
    expected_aq_18 = {
        "phys_mpa0_parent_s0_aqueous_sp": (0.05904, 0.06473, 0.52202),
        "phys_fp32_mpa0_waterpbe_naive_s0_e15_aqueous_sp": (0.05018, 0.05897, 0.46035),
        "phys_fp32_mpa0_waterpbe_wd0_s0_e15_aqueous_sp": (0.04837, 0.05775, 0.46026),
        "phys_mpa0_waterpbe_l2sp_selected_s0_e15_aqueous_sp": (0.04832, 0.05766, 0.46018),
        "phys_mpa0_waterpbe_saft_selected_s0_e15_aqueous_sp": (0.04887, 0.05826, 0.46124),
        "phys_fp32_mpa0_waterpbe_naive_s0_e60_aqueous_sp": (0.07712, 0.10630, 0.46259),
        "phys_fp32_mpa0_waterpbe_wd0_s0_e60_aqueous_sp": (0.05237, 0.06493, 0.46353),
        "phys_mpa0_waterpbe_l2sp_selected_s0_e60_aqueous_sp": (0.05144, 0.06384, 0.46346),
        "phys_mpa0_waterpbe_saft_selected_s0_e60_aqueous_sp": (0.05301, 0.06624, 0.46528),
        "phys_sevennet_parent_s0_aqueous_sp": (0.04640, 0.05114, 0.52462),
        "phys_fp32_sevennet_water_pbe_coupled_s0_e15_aqueous_sp": (0.05132, 0.06216, 0.45684),
        "phys_fp32_sevennet_water_pbe_wd0_s0_e15_aqueous_sp": (0.04654, 0.05163, 0.45970),
        "phys_sevennet_water_pbe_l2sp_selected_s0_e15_aqueous_sp": (0.04648, 0.05162, 0.45954),
        "phys_sevennet_water_pbe_saft_selected_s0_e15_aqueous_sp": (0.04647, 0.05157, 0.46013),
        "phys_fp32_sevennet_water_pbe_coupled_s0_e60_aqueous_sp": (0.08884, 0.11238, 0.45124),
        "phys_fp32_sevennet_water_pbe_wd0_s0_e60_aqueous_sp": (0.04488, 0.04979, 0.45962),
        "phys_sevennet_water_pbe_l2sp_selected_s0_e60_aqueous_sp": (0.04566, 0.05073, 0.45903),
        "phys_sevennet_water_pbe_saft_selected_s0_e60_aqueous_sp": (0.04486, 0.04979, 0.46035),
    }
    ck.check(len(aq_18) == 18 and set(aq_18.keys()) == set(expected_aq_18.keys()), "Exact 18 periodic brine conditions match Table S15")
    for j_aq, (exp_085, exp_168, exp_all) in expected_aq_18.items():
        arec = aq_18[j_aq]
        ck.check(arec["completed_raw_cases"] == 1125, f"{j_aq} 1,125 frames")
        strat = arec["primary_concentration_resolved_ion_force"]
        ck.check_close(round(float(strat["0.853469"]["ion_force_RMSE_eV_A"]), 5), exp_085, tol=1e-6, label=f"{j_aq} 0.8535M")
        ck.check_close(round(float(strat["1.678828"]["ion_force_RMSE_eV_A"]), 5), exp_168, tol=1e-6, label=f"{j_aq} 1.6788M")
        ck.check_close(round(float(arec["pooled_force_RMSE_eV_A"]), 5), exp_all, tol=1e-6, label=f"{j_aq} pooled")

    qjobs = observables["qcell_single_ion_hydration_256_clusters"]["jobs"]
    expected_qc_18_s0 = {
        "qcell_mpa0_parent": (0.0832, 0.1091, 0.1034, 0.1536),
        "qcell_fp32_mpa0_waterpbe_naive_s0_e15": (0.0600, 0.0757, 0.0932, 0.1337),
        "qcell_fp32_mpa0_waterpbe_wd0_s0_e15": (0.0742, 0.0974, 0.1013, 0.1490),
        "qcell_mpa0_waterpbe_l2sp_selected_s0_e15": (0.0738, 0.0969, 0.1013, 0.1492),
        "qcell_mpa0_waterpbe_saft_selected_s0_e15": (0.0745, 0.0978, 0.1014, 0.1493),
        "qcell_fp32_mpa0_waterpbe_naive_s0_e60": (0.0594, 0.0759, 0.0976, 0.1260),
        "qcell_fp32_mpa0_waterpbe_wd0_s0_e60": (0.0757, 0.1004, 0.1036, 0.1486),
        "qcell_mpa0_waterpbe_l2sp_selected_s0_e60": (0.0753, 0.1000, 0.1025, 0.1471),
        "qcell_mpa0_waterpbe_saft_selected_s0_e60": (0.0741, 0.0980, 0.1049, 0.1517),
        "qcell_sevennet_parent": (0.0493, 0.0625, 0.0885, 0.1148),
        "qcell_fp32_sevennet_water_pbe_coupled_s0_e15": (0.0555, 0.0697, 0.0808, 0.1031),
        "qcell_fp32_sevennet_water_pbe_wd0_s0_e15": (0.0512, 0.0668, 0.0796, 0.1029),
        "qcell_sevennet_water_pbe_l2sp_selected_s0_e15": (0.0511, 0.0665, 0.0795, 0.1027),
        "qcell_sevennet_water_pbe_saft_selected_s0_e15": (0.0512, 0.0668, 0.0795, 0.1026),
        "qcell_fp32_sevennet_water_pbe_coupled_s0_e60": (0.0878, 0.1120, 0.0880, 0.1136),
        "qcell_fp32_sevennet_water_pbe_wd0_s0_e60": (0.0522, 0.0685, 0.0685, 0.0865),
        "qcell_sevennet_water_pbe_l2sp_selected_s0_e60": (0.0517, 0.0679, 0.0706, 0.0894),
        "qcell_sevennet_water_pbe_saft_selected_s0_e60": (0.0521, 0.0681, 0.0678, 0.0857),
    }
    ck.check(
        len(qjobs) == 18
        and set(qjobs.keys()) == set(expected_qc_18_s0.keys())
        and all(int(v.get("measured", 0)) == 256 and bool(v.get("metrics")) for v in qjobs.values()),
        "Exact 18 QCell 256-cluster runs match Table S15 with complete cluster coverage",
    )
    for j_qc, (exp_na_mae, exp_na_rmse, exp_cl_mae, exp_cl_rmse) in expected_qc_18_s0.items():
        na_mae, na_rmse = _qcell_ion_stats(qjobs[j_qc], ion_z=11)
        cl_mae, cl_rmse = _qcell_ion_stats(qjobs[j_qc], ion_z=17)
        ck.check_close(round(na_mae, 4), exp_na_mae, tol=1e-6, label=f"{j_qc} Na+ MAE")
        ck.check_close(round(na_rmse, 4), exp_na_rmse, tol=1e-6, label=f"{j_qc} Na+ RMSE")
        ck.check_close(round(cl_mae, 4), exp_cl_mae, tol=1e-6, label=f"{j_qc} Cl- MAE")
        ck.check_close(round(cl_rmse, 4), exp_cl_rmse, tol=1e-6, label=f"{j_qc} Cl- RMSE")

    rep6 = observables["representative_figure6_profiles"]
    f6b = rep6["fig6b_li7ps6_migration_path"]
    ck.check(f6b["edge_id"] == "mp-1211324_8_13_1_1_0" and len(f6b["dft_image_energy_eV"]) == 5 and all(len(v) == 5 for v in f6b["frozen_path_ml_energy_eV"].values()), "Fig. 6b Li7PS6 5-image frozen DFT/ML reference profiles")
    ck.check(set(f6b["relaxed_cineb_7image"]) == {"parent", "naive", "wd0", "l2sp_selected", "saft_selected"} and all(len(v["model_energy_eV"]) == 7 for v in f6b["relaxed_cineb_7image"].values()), "Fig. 6b all 5 7-image relaxed CI-NEB energy curves archived")
    f6c = rep6["fig6c_torsion_scans_24pt"]
    for t_key, exp_case in (("sulfur_spice_e75", "TNet500_minimal/result_fragment_027"), ("chlorine_ani2x_e75", "TNet500_minimal/result_fragment_171")):
        td = f6c[t_key]
        ck.check(td["case_id"] == exp_case and len(td["angles_deg"]) == 24 and len(td["dft_reference_eV"]) == 24, f"Fig. 6c {t_key} 24-pt DFT torsion scan")
        ck.check(set(td["predicted_eV"]) == {"parent", "naive", "wd0", "l2sp_selected", "saft_selected"} and all(len(v) == 24 for v in td["predicted_eV"].values()), f"Fig. 6c {t_key} all 5 24-pt model torsion scans")

    ov = ck.load("training_walltime_memory_overhead.json")["mp0b3_pbe_batch8"]
    ck.check_close(ov["saft_anchor"]["one_time_probe_setup_s"], 4.77, tol=1e-2, label="probe setup s")
    ck.check_close(ov["saft_anchor"]["epoch_wall_s"], 80.39, tol=1e-2, label="SAFT epoch wall s")
    ck.check_close(ov["wd0"]["epoch_wall_s"], 75.75, tol=1e-2, label="No-WD epoch wall s")
    ck.check_close(ov["naive"]["epoch_wall_s"], 84.68, tol=1e-2, label="Naive epoch wall s")
    ck.check_close(ov["saft_anchor"]["peak_allocated_gib"], 4.502, tol=1e-3, label="SAFT peak GiB 4.502")
    ck.check_close(ov["wd0"]["peak_allocated_gib"], 3.136, tol=1e-3, label="No-WD peak GiB 3.136")

    all_disk_jsons = {p.name for p in BENCH.glob("*.json")}
    ck.check(
        len(all_disk_jsons) == 26 and ck.loaded == all_disk_jsons and set(BENCHMARK_SHA256_MANIFEST) == all_disk_jsons,
        f"All 26 benchmark JSONs verified against SHA-256 manifest (missing={sorted(all_disk_jsons - ck.loaded)})",
    )
    tracked_top = [
        ROOT / "README.md",
        ROOT / "LICENSE",
        ROOT / "CITATION.cff",
        ROOT / "pyproject.toml",
        ROOT / "requirements.txt",
        ROOT / "environment.lock.txt",
        ROOT / ".gitignore",
        ROOT / ".gitattributes",
    ]
    repo_files = [p for p in tracked_top if p.is_file()]
    for sub_dir, pat in (("saft", "*.py"), ("scripts", "*.py"), ("tests", "*.py"), ("benchmarks", "*.json")):
        repo_files.extend(sorted((ROOT / sub_dir).glob(pat)))
    ck.check(
        len(repo_files) == 43 and all(b"\r\n" not in p.read_bytes() for p in repo_files),
        f"LF line endings verified across all {len(repo_files)} tracked repository source and archive files",
    )

    print(f"PASS: All {ck.count} archived benchmark, invariant, and SHA-256 checks verified across {len(ck.loaded)} JSON archives on CPU.")


if __name__ == "__main__":
    main()
