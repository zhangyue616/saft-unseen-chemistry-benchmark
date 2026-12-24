# Unseen-Element Degradation and Slice-Anchored Fine-Tuning (SAFT) in Universal Interatomic Potentials

Reference algorithm library, end-to-end SAFT fine-tuning driver, and CPU benchmark verification suite accompanying *"How fine-tuning erodes unseen chemistry in universal interatomic potentials"*.

## Overview

Universal machine-learned interatomic potentials (MLIPs) ship parameter slices spanning 82 to 119 species columns in one shared network, yet downstream studies routinely fine-tune checkpoints on narrow elemental subsets without recording active species masks. This repository provides standalone reference implementations of the checkpoint forensics, blind subnormal coordinate recovery (including unstratified Gaussian, kernel-width, and Student-t priors), slice-anchored fine-tuning (SAFT) and bidirectional slice swaps across MACE, CHGNet, and SevenNet-0, paired frame/cluster bootstrap confidence intervals, and physical observable algorithms together with 26 machine-readable numerical benchmark archives and a zero-GPU verification suite:

1. **Non-Executing Checkpoint Forensics (`saft/static_checkpoint.py`)**: Symbolic `pickle` virtual machine (`StaticPickle`), PyTorch `weights_only=True` default allowlist classifier (`classify_weights_only_globals`), strict `safetensors` parser, and IEEE binary32/binary64 absent-slice bit-identity verifier (`verify_safetensors_absent_bit_identity`) that inspect archives without importing modules or executing deserialization constructors.
2. **Dose-Blind Subnormal Diagnostics & Coordinate Inversion (`saft/inverse_recovery.py`)**: Binary64 coupled and decoupled zero-data-gradient recurrences, element-stratified Generalized Gaussian blind step estimator (`8,193`-node log grid, `281` integer step candidates, `4` calibration and `7` held-out quantiles), and `65,537`-node, `24`-round bracketed coordinate bisection solver (`recover_coordinates_bracketed`) that leaves binary32 subnormals bit-identical.
3. **Slice-Anchored Fine-Tuning (`saft/anchoring.py`, `saft/architectures.py`, `scripts/run_saft_finetune.py`)**: Topology-checked 16-view MACE (`node_embedding`, 9 `SymmetricContraction` tensors, 5 `skip_tp` paths, and `atomic_energies_fn.atomic_energies`, plus 2 global `scale_shift` scalars), CHGNet, SevenNet, and MatterSim species slice extractors, SAFT training primitives (`FrozenSpecies` backward gradient masking + post-step `@torch.no_grad()` `index_copy_` restoration and moment clearing, `PresentResidual` / `PresentDelta` parent-anchored active `E0` offsets, Minkowski-reduced periodic substitution probe generation `generate_probes`, parent force-matching `force_consistency` / `saft_training_step`, `EquivariantNullspaceProjection`, and `select_single_setting_minimax`), and the runnable end-to-end SAFT fine-tuning driver and 134-inorganic / 32-organic configuration matrix (`scripts/run_saft_finetune.py`).
4. **Physical Observable Evaluators & Runners (`saft/physical_metrics.py`)**: Phonopy supercell force-constant parameterization and $16 \times 16 \times 16$ q-mesh evaluation (`evaluate_phonopy_supercell_crystal`), harmonic crystal phonon dynamical stability (`-0.1 THz` criterion excluding translational $\Gamma$ modes) and 300 K Bose-Einstein vibrational Helmholtz free energy, 7-image climbing-image NEB migration relaxations (`run_relaxed_ci_neb`) and 300 K Arrhenius rate ratios, $360^\circ$ molecular torsion energy profiles, paired frame/host/cluster bootstrap 95% confidence intervals (`paired_bootstrap_ci`), and 300 K NVT Langevin aqueous brine dynamics (`run_langevin_nacl_md`, `14.9197 Å` cubic cell via `build_initial_nacl_box`) with periodic radial distribution functions $g_{AB}(r)$ (`110` bins of width `0.05 Å` up to `5.5 Å`).
5. **Archived Benchmark Suite & CPU Verifier (`benchmarks/` & `scripts/verify_paper_benchmarks.py`)**: 26 SHA-256-verified JSON benchmark archives covering the 393-checkpoint public census, 5,852 paired DFT functional shifts, two-mode slice transplantations, CHGNet atomic-reference refit controls, MACE-MP-0b3 and SevenNet-0 blind coordinate inversions, 134 inorganic and 32 organic Pareto evaluations, and 118 downstream physical benchmark evaluations. The CPU verifier (requiring the Python standard library, NumPy, and SciPy) validates every cryptographic SHA-256 file digest, verifies exact 134-inorganic and 32-organic tuple parity with `scripts/run_saft_finetune.py`, recomputes the `weights_only=True` `124 / 8` classification, recomputes the `20,014`-step SevenNet-0 blind Generalized Gaussian optimum, recomputes the single-setting minimax rankings (`1.055499` and `1.070481`), recomputes first-shell radial distribution peaks across all 16 NaCl trajectories, and checks archived statistics and sample counts across the manuscript and Supporting Information without re-running GPU training or raw atomistic inference.

## Quick Start (Pure CPU)

```bash
pip install -r requirements.txt
# (Optional) pinned top-level package versions for the MACE / SevenNet-0 / CHGNet / Phonopy reference environment (`e3nn==0.4.4`):
# pip install -r environment.lock.txt
# (Live MatterSim module inspection uses `mattersim==1.2.0` with `e3nn==0.6.0` in a separate virtual environment.)

# 1. Run end-to-end unit tests across StaticPickle, blind recovery, SAFT training, and physical metrics
python -m unittest discover -s tests -v

# 2. Verify SHA-256 digests, minimax rankings, and archived manuscript/SI statistics across all 26 JSON archives
python scripts/verify_paper_benchmarks.py

# 3. Run a self-contained end-to-end SAFT crystal fine-tuning pass on CPU (or export the full 134 + 32 configuration grid)
python scripts/run_saft_finetune.py --train-demo
python scripts/run_saft_finetune.py --print-benchmark-grid --output benchmark_grid_134_32.json
```

To fine-tune a verified parent MACE, CHGNet, or SevenNet checkpoint on labeled `.extxyz` structures (`REF_energy` and `REF_forces`; pass `--allow-trusted-architecture-globals` for parsed CHGNet/SevenNet checkpoints, add `--allow-uninspected-nested-archive` for nested MACE `.model` archives, and pass `--energy-weight 0.0 --batch-size 8` for force-only liquid water fine-tuning) and export a `safetensors` child archive:

```bash
python scripts/run_saft_finetune.py \
  --checkpoint path/to/parent.model \
  --allow-trusted-architecture-globals \
  --allow-uninspected-nested-archive \
  --architecture mace \
  --train-extxyz path/to/train.extxyz \
  --method saft_anchor \
  --epochs 15 \
  --lambda-force 1.0 \
  --output-safetensors fine_tuned_saft.safetensors
```

## Non-Executing Checkpoint Inspection CLI

```bash
python -m saft.static_checkpoint path/to/checkpoint.model --output inspection_report.json
```

## Benchmark Archive Index & SHA-256 Manifest

| JSON Archive (`benchmarks/`) | Manuscript / SI Figures & Tables | SHA-256 Digest |
| :--- | :--- | :--- |
| `ecosystem_census_393.json` | Fig. 2a, Fig. S1a,b, Tables S1, S2 | `5741390884f8a862198f1c86bcc313062644ae4cd532f16a592dc9310c7be5c9` |
| `public_checkpoint_forensics.json` | Fig. 2b, Fig. S1c,d, Note S2 | `6197c53cb3c720eb5d9bd61ddca2d22d71a10644ef34cb37e73dc4049bb90049` |
| `community_checkpoint_forensics.json` | Table S17, Note S2, Note S6 | `412e1083009a88a02333bc8c483e241861145d63b4056ef9390de2302a22704d` |
| `paired_functional_label_shift_5852.json` | Fig. 3c, Table S3 | `068b26237d319ab7d56083bce173d370e8d76db975e9bf1a22ffcf1be37afbc0` |
| `mace_functional_product_bit_identity.json` | Fig. 2c, Table S4, Note S3 | `8ed40893ef353e924e1a94278983e34503341b0af88a8dec6cc7f32ed6445576` |
| `mace_subnormal_weight_collisions.json` | Fig. 2d, Fig. 4a,b, Tables S4, S6 | `832cc49351cfa5e9015a8fe3f6f7629dcdd0f07d8341d50cfc0d74ef83c11846` |
| `upstream_mace_default_schedule.json` | Fig. 2d, Table S17 | `2206b8f30382667483b52894fb2e166d599bca9b602f3c0ea24e895e1e8d64b8` |
| `mace_two_mode_transplantation.json` | Fig. 3a,b,d, Fig. S1e, Table S5 | `29e34e2cb6905985f9a6905a63397755572e067a97e3946c8c05bd373d6d4c02` |
| `nonmace_two_mode_transplantation.json` | Fig. 3a,b,d, Fig. S1e, Table S5, Note S3 | `6fbc419e6acd2d3b199fb5ed4d264fa6108115a6a1bc798fd60f07b063359358` |
| `nonmace_forward_decay.json` | Note S3 | `86c20cfc63ee51281da481ebe86e949bab470c5b8dea16c59a2ad4b746ee45a1` |
| `sevennet_subnormal_weight_collisions.json` | Fig. 4c, Table S4 | `82c10b35b99a8d2a731e460aaef119535a0453e0702af077439ad1ef22bb4698` |
| `sevennet_blind_transfer_15runs.json` | Fig. 4c, Tables S6, S7 | `38a2761d776f9e39670400ba7265fc71f956013e9c211fde28802e50b2f500f2` |
| `single_setting_minimax_selection.json` | Fig. 5a, Table S8 | `525f3ffa4390e9c824ac1e47ade06e69231ce1319c87362ada1459e169d60f7f` |
| `minimax_selection_provenance.json` | Tables 1, S8–S10, Note S5 | `6a77c738c8f118d4f8c4e9de8cdf86fea498583659590cb8ed79ef370143644d` |
| `saft_bitwise_slice_identity.json` | Fig. 5a, Note S5 | `38e45b3e835efb547fbf0fb2343f6afa69dc5fb6604d9b7577f2e2c69b0f56b5` |
| `inorganic_pareto_134runs.json` | Fig. 5a,b, Table 1, Table S9 | `efc59fa70d16e5abe4cfa38cba2e2546b6187791e1f97e02664d53bcea32d4af` |
| `organic_pareto_32runs.json` | Fig. 5c,d, Table 1, Table S10 | `42b3270ffbc5306d2681df82540cae02b9d14885533b35eba52673ed23f7bcd1` |
| `saft_three_factor_ablation.json` | Fig. 5c, Table S16, Note S6 | `683d7b455f40cbf0079000762927edfd1df86e23ecdb926156ecf80a8db9ffa3` |
| `training_walltime_memory_overhead.json` | Table S16, Note S5 | `f1ea90d19f793228af0350aea29f891b60fde84d7f05f46bcdb6f4ea36c176e9` |
| `physical_benchmarks_coverage.json` | Fig. 6, Table 2, Tables S1, S11–S15 | `6b194fed0fc820a70f845b5842943fb8adf92d281eaeb70daef8b6a0b4646258` |
| `physical_observables_summary.json` | Fig. 6, Fig. S3, Table 2, Tables S11, S13–S15 | `cf7dd44874f5aa64b182837fd6238b60cb1abd660e61714d173df7a2d2b31d72` |
| `solid_electrolyte_paired_barriers.json` | Fig. 6b, Fig. S2a,b, Table 2, Table S12 | `20785d52e5792b062d891a68ce62c090b523d6cddedcddf82711afaa0dd9454e` |
| `sevennet_sse65_rate_panel.json` | Fig. 6b, Fig. S2b, Table S12 (CPU rate-ratio panel) | `cf689c9c0f46d70f1942257f9c4ddd60feb0fb178cd7cb8c52883cbec95e864e` |
| `solid_electrolyte_cineb_35paths.json` | Fig. 6b, Fig. S2c, Table 2, Table S12 | `65b82551845cbc0ef4d03e0b6f0defea189a3bac7b8fa52f5e0817d0007c5e0e` |
| `spice_torsion_2seed_summary.json` | Fig. 6c, Fig. S3a, Tables S13, S16 | `45b732a82ea3b9bf7b87ab2f3a6a6da9e68269e20cc1d109df6f1c66517dd1aa` |
| `torsion_fp32_vs_fp64_precision.json` | Fig. S3b, Table S13, Table S16, Note S6 | `205591b8c4d84b4e7e4688b0e3b34ad179d5a06c09f15005a392f4c92f71a4e9` |

## JSON Schema Key Glossary & Upstream Dataset Provenance

- **Method & dose keys**: `parent` (untuned foundation checkpoint), `naive` (MACE coupled $L_2$ weight decay under Adam with AMSGrad, $\lambda = 5 \times 10^{-7}$ on interaction, product, and readout weights and $\lambda = 0$ on `node_embedding` and `skip_tp` paths, with least-squares active $E_0$ refitting and zeroed absent $E_0$; `inorganic_pareto_134runs.json` archives `naive_replicate` on `mp0b3` PBE seed 1 as a repeat of `naive` on a second GPU, NVIDIA A100 80 GB, corresponding to the seed-1 replicate tag `fp32_mp0b3_pbe_coupled_s1` with `method="naive"` in `mace_two_mode_transplantation.json` and `mace_subnormal_weight_collisions.json`), `coupled` (CHGNet and SevenNet-0 coupled $L_2$ weight decay under standard Adam with `amsgrad=False`, $\lambda = 5 \times 10^{-7}$, retaining parent $E_0$), `wd0` (zero weight decay $\lambda = 0$, referred to as `No-WD` in the manuscript), `adamw_001` / `adamw_01` (decoupled AdamW controls at $\lambda \in \{10^{-3}, 10^{-2}\}$), `l2sp_selected` / `l2sp_a0001` (single-setting minimax L2-SP winner with frozen $\alpha = 10^{-4}$ and $\lambda = 5 \times 10^{-7}$; grid candidates `l2sp_a0001..l2sp_a1` span $\alpha \in \{10^{-4}, 10^{-3}, 10^{-2}, 10^{-1}\}$), `saft_selected` / `saft_anchor` / `saft_anchor_l1` (single-setting minimax SAFT winner with frozen $\lambda_{\text{force}} = 1.0$, $\lambda = 5 \times 10^{-7}$ on active weights, $0.0$ on `PresentResidual.delta` / `PresentDelta.delta`, and bitwise locked absent slices; grid candidates `saft_anchor_l005..l1` span $\lambda_{\text{force}} \in \{0.05, 0.2, 1.0\}$), `saft_ns` (single calibration candidate combining structural SAFT with 95%-variance probe-calibrated equivariant nullspace projection and $\lambda_{\text{force}} = 0$), `lpft` (3-epoch readout-warmed linear-probing then fine-tuning), `lpft_anchor_l005..l1` (3-epoch readout-warmed LP-FT + SAFT across $\lambda_{\text{force}} \in \{0.05, 0.2, 1.0\}$), `replay` (two-head 1:1 target-to-external replay control), `lora` (frozen-base rank-4 `MatrixLoRA` / `PathLoRA` with $\lambda = 5 \times 10^{-7}$), and `saft_noprobe` (zero-probe structural SAFT ablation control with $\lambda_{\text{force}} = 0$ and $\lambda = 5 \times 10^{-7}$); `e1..e75` denote completed fine-tuning epochs (`1, 5, 15, 45, 60, 75`) and `s0..s2` denote random training/MD seeds (`0, 1, 2`).
- **Archive record & job prefix conventions**: all fine-tuning trajectories in the benchmark run in IEEE binary32 (`FP32`), including `l2sp_selected` and `saft_selected` evaluation IDs that omit the `fp32_` prefix (e.g., `fp32_mp0b3_pbe_l2sp_a0001_s0` and `mp0b3_pbe_saft_selected_s0`), while `fp32_scratch_mp0b3_pbe_naive_s0` denotes the unpretrained random-weight MACE-MP-0b3 PBE dose control; `pareto_inorganic_heldout150`, `pareto_organic_32runs`, and `organic_pareto_transfer` denote the 150-crystal inorganic, 32-run organic, and transferred organic Pareto evaluation groups in `minimax_selection_provenance.json`; `phys_`, `sse_`, and `qcell_` prefix physical observable evaluation IDs (`phonon`, `neb_sp`, `neb_relax_sse`, `torsion`, `md`, `aqueous_sp` periodic brines, and `qcell_` 256-cluster single-ion hydration; in `solid_electrolyte_paired_barriers.json`, `sse_phase_extension:<edge_id>:frozen_dft` identifies phase-verified frozen DFT Li-ion migration path inputs and `transport_evidence_tier` records the upstream Li-ion conductor source tier); `waterpbe` / `water_pbe` denote force-only bulk liquid water PBE fine-tuning (`w_F = 100, w_E = 0`, `1,000` training and `526` validation frames of `64` $\mathrm{H_2O}$ molecules, `192` atoms, indices `0:1000` and `1000:1526` from `https://doi.org/10.5281/zenodo.17509496`).
- **Evaluation split keys & upstream dataset sources**:
  - Inorganic paired PBE / r²SCAN splits (`5,852` unique crystal geometries from the official MatPES v2025.1 paired PBE and r²SCAN release, `materialyze/matpes` tag `v2025.1`, Kaplan et al., `https://arxiv.org/abs/2503.04070`, `https://matpes.ai`, comprising `4,277` `matpes-*` 2DIRECT-sampled molecular-dynamics trajectory frames and `1,575` Materials Project `mp-*` crystal structures, `https://next-gen.materialsproject.org`, Jain et al., `https://doi.org/10.1063/1.4812323`, recalculated at identical ordered atomic positions and cells under both PBE and r²SCAN; ordered `structure_id` and `original_mp_id` lists archived in `paired_functional_label_shift_5852.json`; the separate `1:1` external DFT replay control samples `6,000` MPtrj frames with `<= 128` atoms at `seed = 0` after excluding all `5,852` target benchmark structures, Deng et al., `https://doi.org/10.1038/s42256-023-00716-3`, with all `6,000` ordered `[material_id, frame_id, frame_sha256]` identifiers and upstream/pool SHA-256 digests archived under `mptrj_replay_pool_6000` in `inorganic_pareto_134runs.json`): `train` (`3,692` Li–Mn–Co–Ni–O cathode frames), `valid` (`410` validation cathode frames), `heldout` (`150` held-out cathode test frames; partitions are strictly disjoint at the geometry/frame level, while `304 / 410` validation frames across `127` upstream `material_id`s and `113 / 150` held-out cathode frames across `69` upstream `material_id`s share a parent Materials Project polymorph ID with distinct trajectory frames in `train`), `mixed1000` (`1,000` crystals mixing active and absent species), `metals300` (`300` absent-metal-enriched crystals with `2,214 / 2,646` Cartesian force components on absent atoms), and `halides300` (`300` absent-halide/chalcogenide-enriched crystals with `3,339 / 3,624` Cartesian force components on absent atoms; `absent600` = `metals300` $\cup$ `halides300`).
  - Organic splits (`organic_pareto_32runs.json`, with complete ordered group/conformer selectors archived in `datasets.spice` and `datasets.ani`): `spice` (SPICE $\omega$B97M-D3BJ/def2-TZVPPD, `https://doi.org/10.1038/s41597-022-01882-6`: `1,576` C/H/N/O `train` molecular frames across `158` neutral molecules and `400` C/H/N/O held-out `valid` molecular frames across `40` neutral molecules from SPICE Test Set 1 `https://doi.org/10.5281/zenodo.11455132` recorded under `spice_small:holdout`, plus `1,000` F/Cl/S-bearing `mixed` molecular frames across `229` molecular graphs from `https://doi.org/10.5281/zenodo.8222043`) and `ani` (ANI-2x $\omega$B97X/6-31G(d), `https://doi.org/10.1021/acs.jctc.0c00121`, `https://doi.org/10.5281/zenodo.10108942`: `1,576` C/H/N/O `train` molecular frames across `508` composition clusters, `400` C/H/N/O held-out `valid` molecular frames across `120` composition clusters recorded under `ani2x:valid`, and `1,000` F/Cl/S-bearing `mixed` molecular frames across `568` composition clusters).
  - Downstream physical benchmarks (`118` reported evaluations across 7 suites: `19 + 15 + 15 + 17 + 16 + 18 + 18 = 118`; full `mp_id` and path provenance in `physical_observables_summary.json`, `solid_electrolyte_paired_barriers.json`, and `solid_electrolyte_cineb_35paths.json`):
    1. **Harmonic crystal phonons (`19` evaluations)**: `200` dynamically stable reference crystals from PhononDB at NIMS Materials Data Repository (`https://mdr.nims.go.jp`, `100` all-absent + `100` mixed oxide/halide crystals; `3,800` crystal evaluations);
    2. **Fixed-cell solid-electrolyte migration barriers (`15` evaluations)**: `65` frozen DFT Li-ion migration paths (`341` images across `20` hosts; Fig. 6b and Fig. S2a display $\mathrm{Li_7PS_6}$ path `mp-1211324_8_13_1_1_0`);
    3. **Relaxed CI-NEB solid-electrolyte migration barriers (`15` evaluations)**: `35` phase-verified 7-image relaxed CI-NEB paths (`27` LiTraj paths, `https://github.com/AIRI-Institute/LiTraj`, and `8` FP-DeErr paths, `https://doi.org/10.6084/m9.figshare.33332610`, with all `15 x 35` per-path strict convergence flags and barrier errors archived in `solid_electrolyte_cineb_35paths.json`);
    4. **Heteroatom organic torsion scans (`17` evaluations)**: `115` cyclic 24-point dihedral scans (`106` TorsionNet500 and `9` OpenFF Biaryl scans across `112` heteroatom molecules from the MACE-OFF23 SPICE TorsionDrive DFT archive, `https://doi.org/10.5281/zenodo.11385284`, evaluated in single-conformer FP32 via ASE `MACECalculator` and in 8-conformer matched FP64 batches, plus the controlled $2 \times 2$ `{FP32, FP64}` $\times$ `{batch 1, batch 8}` precision panel; `3,910` curves);
    5. **Aqueous NaCl Langevin molecular dynamics (`16` evaluations)**: `16` $300\text{ K}$ `1 M` NaCl NVT trajectories (`10` seed 0 + `6` seed 1; `328` atoms = `108` $\mathrm{H_2O}$ + `2` $\mathrm{NaCl}$ in a `14.9197 Å` periodic cubic cell deterministically generated by `build_initial_nacl_box(seed=20261128)`, `110,000` steps);
    6. **Periodic concentrated aqueous NaCl brines (`18` evaluations)**: `1,125` periodic `revPBE0-D3` test snapshots (`750` at `0.8535 M` and `375` at `1.6788 M`, Hetzel & Stein, `https://doi.org/10.1002/cphc.70385`, archived in `https://doi.org/10.5281/zenodo.18108882`; companion training archive `https://doi.org/10.5281/zenodo.17302686`);
    7. **Gas-phase single-ion hydration clusters (`18` evaluations)**: `256` QCell $\mathrm{Na^+/Cl^-(H_2O)}_n$ clusters (`https://doi.org/10.5281/zenodo.18385612`, `https://doi.org/10.1088/3050-287X/ae5267`).

## Citation & License

Citation metadata is provided in [`CITATION.cff`](CITATION.cff):

```bibtex
@misc{zhang2026saft,
  author       = {Zhang, Yue},
  title        = {How fine-tuning erodes unseen chemistry in universal interatomic potentials},
  year         = {2026},
  howpublished = {\url{https://github.com/zhangyue616/saft-unseen-chemistry-benchmark}}
}
```

Released under the [MIT License](LICENSE).
