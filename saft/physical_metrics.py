"""Task-level metrics. Energies in eV; lengths in Angstrom. CPU NumPy only."""
import numpy as np
KB_EV = 8.617333262145e-05

def _profiles(reference, predicted):
    r, p = (np.asarray(reference, dtype=float), np.asarray(predicted, dtype=float))
    if r.ndim != 1 or r.shape != p.shape or r.size < 3 or (not np.all(np.isfinite(r))) or (not np.all(np.isfinite(p))):
        raise ValueError('Profiles require matching finite vectors with at least three points')
    return (r, p)

def torsion_metrics(reference, predicted, angles_deg=None, temperature=298.15):
    """Compute minimum-aligned dihedral torsion barrier error, curve MAE/RMSE, and discrete equal-grid Boltzmann JS divergence."""
    r, p = _profiles(reference, predicted)
    if temperature <= 0:
        raise ValueError('temperature must be positive')
    r = r - r.min()
    p = p - p.min()
    err = p - r
    pr = np.exp(-r / (KB_EV * temperature))
    pr /= pr.sum()
    pp = np.exp(-p / (KB_EV * temperature))
    pp /= pp.sum()
    m = (pr + pp) / 2

    def kl(a, b):
        nz = a > 0
        return np.sum(a[nz] * np.log(a[nz] / b[nz]))
    result = {'curve_rmse_eV': float(np.sqrt(np.mean(err ** 2))), 'curve_mae_eV': float(np.mean(abs(err))), 'barrier_reference_eV': float(r.max()), 'barrier_predicted_eV': float(p.max()), 'barrier_error_eV': float(p.max() - r.max()), 'reference_argmin': int(r.argmin()), 'predicted_argmin': int(p.argmin()), 'equal_grid_boltzmann_JS_nats': float((kl(pr, m) + kl(pp, m)) / 2), 'temperature_K': temperature, 'population_semantics': 'discrete equal-grid populations; no vibrational or solvent entropy correction'}
    if angles_deg is not None:
        a = np.asarray(angles_deg, float)
        if a.shape != r.shape:
            raise ValueError('angles shape differs from energies')
        minima = a[np.isclose(r, 0, atol=1e-08, rtol=0)]
        d = np.abs((a[p.argmin()] - minima + 180) % 360 - 180)
        result['preferred_grid_angle_error_deg'] = float(d.min())
    return result

def neb_metrics(reference, predicted):
    """Compute forward/reverse barrier errors, endpoint energy error, and profile RMSE on fixed reference path images."""
    r, p = _profiles(reference, predicted)
    r = r - r[0]
    p = p - p[0]
    rf, pf = (r.max(), p.max())
    rr, pr = (rf - r[-1], pf - p[-1])
    return {'protocol': 'static model energies on finalized DFT images', 'forward_barrier_reference_eV': float(rf), 'forward_barrier_predicted_eV': float(pf), 'forward_barrier_error_eV': float(pf - rf), 'reverse_barrier_error_eV': float(pr - rr), 'endpoint_energy_difference_error_eV': float(p[-1] - r[-1]), 'global_energy_range_error_eV': float(np.ptp(p) - np.ptp(r)), 'profile_rmse_eV': float(np.sqrt(np.mean((p - r) ** 2)))}

def periodic_rdf(frames, species_a='O', species_b='O', r_max=5.0, bins=100):
    """Finite-N normalized periodic RDF. Refuses gas-phase clusters and oversized cutoffs."""
    from ase.geometry import find_mic, minkowski_reduce
    if r_max <= 0 or bins < 1:
        raise ValueError('positive cutoff and bin count required')
    edges = np.linspace(0, r_max, bins + 1)
    hist = np.zeros(bins)
    denom = np.zeros(bins)
    shells = 4 * np.pi / 3 * np.diff(edges ** 3)
    centers = 0
    nframes = 0
    same = species_a == species_b
    for atoms in frames:
        if not np.all(atoms.pbc) or atoms.get_volume() <= 0:
            raise ValueError('A liquid RDF requires a 3D periodic cell; gas clusters are not liquid references')
        reduced, _ = minkowski_reduce(atoms.cell, atoms.pbc)
        if r_max > 0.5 * np.linalg.norm(reduced, axis=1).min() + 1e-09:
            raise ValueError('RDF cutoff exceeds half the shortest reduced cell translation')
        symbols = np.array(atoms.get_chemical_symbols())
        a = np.flatnonzero(symbols == species_a)
        b = np.flatnonzero(symbols == species_b)
        if not len(a) or not len(b):
            raise ValueError('requested RDF species missing')
        if same:
            ii, jj = np.triu_indices(len(a), k=1)
            vec = atoms.positions[a[ii]] - atoms.positions[a[jj]]
            pairs = len(a) * (len(a) - 1) / 2
        else:
            vec = (atoms.positions[a, None] - atoms.positions[None, b]).reshape(-1, 3)
            pairs = len(a) * len(b)
        if pairs <= 0:
            raise ValueError('need at least one distinct pair')
        _, dist = find_mic(vec, atoms.cell, atoms.pbc)
        hist += np.histogram(dist, bins=edges)[0]
        denom += pairs * shells / atoms.get_volume()
        centers += len(a)
        nframes += 1
    if not nframes:
        raise ValueError('no RDF frames')
    return {'r_A': ((edges[1:] + edges[:-1]) / 2).tolist(), 'g_r': (hist / denom).tolist(), 'coordination_number': (np.cumsum(hist) * (2 if same else 1) / centers).tolist(), 'counts': hist.astype(int).tolist(), 'n_frames': nframes, 'species': [species_a, species_b], 'normalization': 'finite-N pair count / instantaneous cell volume; no self pairs'}

def phonon_frequency_metrics(reference_thz, predicted_thz, imaginary_tolerance_thz=0.1):
    r, p = (np.asarray(reference_thz, float), np.asarray(predicted_thz, float))
    if r.shape != p.shape or not np.all(np.isfinite(r)) or (not np.all(np.isfinite(p))):
        raise ValueError('matching finite frequency grids required')
    r = np.sort(r, axis=-1)
    p = np.sort(p, axis=-1)
    return {'sorted_frequency_rmse_THz': float(np.sqrt(np.mean((r - p) ** 2))), 'reference_min_THz': float(r.min()), 'predicted_min_THz': float(p.min()), 'reference_imaginary_modes': int(np.count_nonzero(r < -imaginary_tolerance_thz)), 'predicted_imaginary_modes': int(np.count_nonzero(p < -imaginary_tolerance_thz)), 'imaginary_tolerance_THz': imaginary_tolerance_thz, 'mode_pairing': 'sorted eigenfrequencies at identical q points; not eigenvector tracking'}

def evaluate_harmonic_phonon_stability(mesh_frequencies_thz: np.ndarray, gamma_frequencies_thz: np.ndarray, gamma_eigenvectors: np.ndarray, primitive_masses: np.ndarray, *, imaginary_tolerance_thz: float=0.1) -> dict:
    """Evaluate dynamical stability (`min >= -0.1 THz`) after removing the 3 translational Gamma modes by mass-weighted overlap."""
    freq = np.asarray(mesh_frequencies_thz, dtype=float)
    g = np.asarray(gamma_frequencies_thz, dtype=float)
    eig = np.asarray(gamma_eigenvectors)
    mass = np.sqrt(np.asarray(primitive_masses, dtype=float))
    trans = np.zeros((3 * len(mass), 3), dtype=float)
    for axis in range(3):
        trans[axis::3, axis] = mass / np.linalg.norm(mass)
    overlap = np.sum(np.abs(trans.T.conj() @ eig) ** 2, axis=0)
    trans_ids = np.argsort(overlap)[-3:]
    physical_gamma = np.delete(g, trans_ids)
    min_all = min(float(freq.min()), float(physical_gamma.min()) if len(physical_gamma) else float('inf'))
    return {'min_mesh_frequency_THz': float(freq.min()), 'min_including_nontranslation_Gamma_THz': min_all, 'unstable': bool(min_all < -imaginary_tolerance_thz), 'highest_Gamma_optical_THz': float(physical_gamma.max()) if len(physical_gamma) else None, 'Gamma_translation_indices': trans_ids.tolist()}

def equal_prefactor_arrhenius_rate_ratio_300K(barrier_error_ev: float, temperature_k: float=300.0) -> float | None:
    """Compute `exp(|Delta E_a| / (k_B * T))` at 300 K (capped against overflow for `|Delta E_a| >= 18 eV`)."""
    ae = abs(float(barrier_error_ev))
    if ae >= 18.0:
        return None
    return float(np.exp(ae / (KB_EV * temperature_k)))
PLANCK_THZ_TO_EV = 0.004135667696923859
KCAL_PER_EV = 23.06054783061903

def bose_einstein_vibrational_helmholtz_mev_atom(mesh_frequencies_thz: np.ndarray, n_primitive_atoms: int, temperature_k: float=300.0, *, gamma_frequencies_thz: np.ndarray | None=None, gamma_eigenvectors: np.ndarray | None=None, primitive_masses: np.ndarray | None=None) -> float:
    """Compute 300 K Bose-Einstein vibrational Helmholtz free energy per atom (meV/atom) on strictly positive [N_q, 3*N_prim] mesh frequencies and mandatory >=0 non-translational Gamma modes."""
    freq = np.asarray(mesh_frequencies_thz, dtype=np.float64)
    if freq.ndim != 2 or n_primitive_atoms <= 0 or freq.shape[1] != 3 * int(n_primitive_atoms) or (not np.all(freq > 0.0)):
        raise ValueError('Strictly positive [N_q, 3*N_prim] mesh frequencies (THz) required.')
    if gamma_frequencies_thz is None or gamma_eigenvectors is None or primitive_masses is None:
        raise ValueError('gamma_frequencies_thz, gamma_eigenvectors, and primitive_masses are required to enforce non-translational Gamma-mode >= 0 THz admissibility.')
    g_rep = evaluate_harmonic_phonon_stability(freq, gamma_frequencies_thz, gamma_eigenvectors, primitive_masses, imaginary_tolerance_thz=0.0)
    if g_rep['min_including_nontranslation_Gamma_THz'] < 0.0:
        raise ValueError('Non-translational Gamma modes must satisfy f_Gamma >= 0 THz for free-energy admissibility.')
    hf_ev = PLANCK_THZ_TO_EV * freq
    kbt_ev = KB_EV * float(temperature_k)
    terms_ev = 0.5 * hf_ev + kbt_ev * np.log1p(-np.exp(-hf_ev / kbt_ev))
    f_ev_per_atom = float(terms_ev.sum()) / (float(n_primitive_atoms) * float(freq.shape[0]))
    return 1000.0 * f_ev_per_atom

def evaluate_torsion_scan_24pt(ref_e_ev, pred_e_ev, angles_deg, tol_ev: float=1e-08) -> dict:
    """Evaluate a 24-point (15-degree) cyclic torsion scan via non-increasing ring reachability (`ref[j] <= ref[i] + tol_ev`)."""
    ref, pred, angles = (np.asarray(a, dtype=np.float64) for a in (ref_e_ev, pred_e_ev, angles_deg))
    if ref.shape != (24,) or pred.shape != (24,) or angles.shape != (24,) or (not np.isfinite(ref).all()) or (not np.isfinite(pred).all()) or (not np.isfinite(angles).all()) or (not np.all(np.diff(angles) == 15)):
        raise ValueError('A complete finite 24-point uniform (15-degree) torsion scan is required.')
    true_min = np.flatnonzero(ref <= ref.min() + tol_ev)
    pred_min = np.flatnonzero(pred <= pred.min() + tol_ev)
    regrets = []
    for idx in pred_min:
        seen = {int(idx)}
        stack = [int(idx)]
        while stack:
            n = stack.pop()
            for j in ((n - 1) % 24, (n + 1) % 24):
                if j not in seen and ref[j] <= ref[n] + tol_ev:
                    seen.add(j)
                    stack.append(j)
        regrets.append(float(ref[list(seen)].min() - ref.min()))
    definite_flip = bool(min(regrets) > tol_ev)
    possible_flip = bool(max(regrets) > tol_ev)
    ambiguous_tied = bool(min(regrets) <= tol_ev < max(regrets))
    span_err_kcal = float(abs(np.ptp(ref) - np.ptp(pred)) * KCAL_PER_EV)
    return {'dft_barrier_kcal_mol': float(np.ptp(ref) * KCAL_PER_EV), 'model_barrier_kcal_mol': float(np.ptp(pred) * KCAL_PER_EV), 'abs_barrier_error_kcal_mol': span_err_kcal, 'exceeds_1kcal_mol': bool(span_err_kcal > 1.0), 'predicted_minimum_indices': pred_min.tolist(), 'grid_minimum_changed': not bool(np.intersect1d(true_min, pred_min).size), 'dft_basin_changed': definite_flip, 'possible_basin_flip': possible_flip, 'ambiguous_tied_basins': ambiguous_tied}

def run_relaxed_ci_neb(dft_reference_images, calculator, *, fmax_ev_a: float=0.05, endpoint_max_steps: int=150, band_max_steps: int=150, maxstep_a: float=0.1) -> dict:
    """Pre-relax fixed-cell endpoints with FIRE, build a 7-image IDPP MIC path, and relax via improved-tangent CI-NEB."""
    from ase.mep import NEB
    from ase.optimize import FIRE
    end0 = dft_reference_images[0].copy()
    end1 = dft_reference_images[-1].copy()
    endpoints_meta = []
    for ep in (end0, end1):
        ep.calc = calculator
        opt_ep = FIRE(ep, logfile=None, maxstep=maxstep_a)
        conv_ep = bool(opt_ep.run(fmax=fmax_ev_a, steps=endpoint_max_steps))
        max_f = float(np.linalg.norm(ep.get_forces(), axis=1).max())
        endpoints_meta.append({'converged': conv_ep and max_f < fmax_ev_a, 'steps': int(opt_ep.nsteps), 'max_force_eV_A': max_f})
    images = [end0] + [end0.copy() for _ in range(5)] + [end1]
    for im in images:
        im.calc = calculator
    band = NEB(images, climb=False, method='improvedtangent', allow_shared_calculator=True, parallel=False)
    band.interpolate(method='idpp', mic=True)
    band.climb = True
    opt_band = FIRE(band, logfile=None, maxstep=maxstep_a)
    conv_band = bool(opt_band.run(fmax=fmax_ev_a, steps=band_max_steps))
    resid = float(band.get_residual())
    strict_conv = bool(endpoints_meta[0]['converged'] and endpoints_meta[1]['converged'] and conv_band and (resid < fmax_ev_a))
    ml_e = np.array([float(im.get_potential_energy()) for im in images], dtype=np.float64)
    dft_e = np.array([float(im.get_potential_energy()) for im in dft_reference_images], dtype=np.float64)
    fwd_ml = float(ml_e.max() - ml_e[0])
    fwd_dft = float(dft_e.max() - dft_e[0])
    err = abs(fwd_ml - fwd_dft)
    return {'strict_converged': strict_conv, 'endpoints': endpoints_meta, 'band_steps': int(opt_band.nsteps), 'band_residual_eV_A': resid, 'forward_barrier_eV': fwd_ml, 'dft_forward_barrier_eV': fwd_dft, 'abs_forward_barrier_error_eV': err, 'arrhenius_rate_ratio_300K': equal_prefactor_arrhenius_rate_ratio_300K(err)}

def _original_water_oh_bonds(atoms) -> list[list[tuple[int, int]]]:
    """Bind each initial water molecule's oxygen to its two covalent hydrogens at step 0."""
    from ase.geometry import get_distances
    nums = np.asarray(atoms.get_atomic_numbers(), dtype=int)
    mol_ids = atoms.arrays.get('molecule_id')
    bonds: list[list[tuple[int, int]]] = []
    if mol_ids is not None:
        for label in np.unique(mol_ids):
            mask = mol_ids == label
            ox = np.flatnonzero(mask & (nums == 8))
            hy = np.flatnonzero(mask & (nums == 1))
            if ox.size == 1 and hy.size == 2:
                bonds.append([(int(ox[0]), int(hy[0])), (int(ox[0]), int(hy[1]))])
        if bonds:
            return bonds
    o_idx = np.flatnonzero(nums == 8)
    h_idx = np.flatnonzero(nums == 1)
    if o_idx.size > 0 and h_idx.size >= 2:
        _, dists = get_distances(atoms.positions[o_idx], atoms.positions[h_idx], cell=atoms.cell, pbc=atoms.pbc)
        for row_i, o_atom in enumerate(o_idx):
            order = np.argsort(dists[row_i])[:2]
            bonds.append([(int(o_atom), int(h_idx[order[0]])), (int(o_atom), int(h_idx[order[1]]))])
    return bonds

def build_initial_nacl_box(*, seed: int=20261128, n_water: int=108, n_salt_pairs: int=2, concentration_mol_l: float=1.0):
    """Deterministically construct the geometric 1 M aqueous NaCl starting cell (328 atoms = 108 H2O + 2 NaCl on a 5^3 grid with rigid water orientations and farthest-site ions)."""
    from ase import Atoms
    from ase.geometry import find_mic
    from scipy.spatial.transform import Rotation

    n_grid_sites = 125
    if n_water <= 0 or n_salt_pairs <= 0 or n_water + 2 * n_salt_pairs > n_grid_sites or concentration_mol_l <= 0.0:
        raise ValueError('Invalid water/ion counts or concentration for 5^3 geometric starting box.')
    volume = float(n_salt_pairs) / (float(concentration_mol_l) * 6.02214076e23 * 1e-27)
    length = volume ** (1.0 / 3.0)
    rng = np.random.default_rng(int(seed))
    grid = (np.indices((5, 5, 5)).reshape(3, -1).T + 0.5) * (length / 5.0)
    order = rng.permutation(len(grid))
    symbols: list[str] = []
    xyz: list[np.ndarray] = []
    molecule_ids: list[int] = []
    angle = np.deg2rad(104.52)
    oh = 0.9572
    water = np.array([[0.0, 0.0, 0.0], [oh, 0.0, 0.0], [oh * np.cos(angle), oh * np.sin(angle), 0.0]], dtype=np.float64)
    for idx, site in enumerate(grid[order[:n_water]]):
        orient = Rotation.random(random_state=rng).as_matrix()
        xyz.extend(water @ orient.T + site)
        symbols.extend(['O', 'H', 'H'])
        molecule_ids.extend([idx] * 3)
    available = grid[order[n_water:]]
    chosen: list[np.ndarray] = []
    for _ in range(2 * n_salt_pairs):
        if not chosen:
            j = 0
        else:
            _, dist = find_mic((available[:, None, :] - np.array(chosen)[None, :, :]).reshape(-1, 3), np.eye(3) * length, [True] * 3)
            j = int(np.argmax(dist.reshape(len(available), len(chosen)).min(axis=1)))
        chosen.append(available[j])
        available = np.delete(available, j, axis=0)
    xyz.extend(chosen)
    for pair_idx in range(n_salt_pairs):
        symbols.extend(['Na', 'Cl'])
        molecule_ids.extend([n_water + 2 * pair_idx, n_water + 2 * pair_idx + 1])
    at = Atoms(symbols, positions=xyz, cell=[length] * 3, pbc=True)
    at.wrap()
    at.arrays['molecule_id'] = np.array(molecule_ids, dtype=int)
    vec = at.positions[:, None, :] - at.positions[None, :, :]
    _, dist_all = find_mic(vec.reshape(-1, 3), at.cell, at.pbc)
    dist_mat = dist_all.reshape(len(at), len(at))
    inter_mask = np.not_equal.outer(at.arrays['molecule_id'], at.arrays['molecule_id'])
    if float(dist_mat[inter_mask].min()) < 0.9:
        raise ValueError('Initial intermolecular collision (< 0.9 A) in geometric NaCl box.')
    at.info.update(
        concentration_mol_L=float(n_salt_pairs) / (at.get_volume() * 1e-27 * 6.02214076e23),
        initial_state='geometric starting box; separate 5 ps per-model equilibration precedes 50 ps production',
        construction_seed=int(seed),
    )
    return at


def run_langevin_nacl_md(initial_box=None, calculator=None, *, total_steps: int=110000, equilibration_steps: int=10000, save_interval: int=20, timestep_fs: float=0.5, temperature_k: float=300.0, friction_per_fs: float=0.01, seed: int=0, temperature_stop_k: float=10000.0, min_pair_distance_stop_a: float=0.4, oh_diagnostic_fraction: float=0.2, oh_persistence_fs: float=100.0, rdf_r_max: float=5.5, rdf_bins: int=110) -> dict:
    """Integrate 300 K NVT Langevin dynamics (defaulting to `build_initial_nacl_box(seed=20261128)` when `initial_box` is None) with original-water covalent O-H (0.6-1.5 A for >=100 fs in production) and severe-abort monitoring."""
    if calculator is None:
        raise ValueError('An ASE calculator is required for run_langevin_nacl_md.')
    from ase import units
    from ase.constraints import FixCom
    from ase.geometry import get_distances
    from ase.md.langevin import Langevin
    try:
        from ase.md.velocitydistribution import Stationary, thermalize_momenta as _init_momenta
    except ImportError:  # pragma: no cover
        from ase.md.velocitydistribution import MaxwellBoltzmannDistribution as _mbd, Stationary

        def _init_momenta(at, temp_k, *, rng):
            _mbd(at, temperature_K=temp_k, rng=rng)

    from scipy.spatial import cKDTree
    atoms = build_initial_nacl_box() if initial_box is None else initial_box.copy()
    if not np.all(atoms.pbc):
        raise ValueError('Bulk NaCl Langevin MD requires 3D periodic boundary conditions.')
    box_diag = np.diag(atoms.cell.array).astype(np.float64)
    is_orthorhombic = bool(np.allclose(atoms.cell.array, np.diag(box_diag)))
    rng = np.random.default_rng(seed)
    _init_momenta(atoms, temperature_k, rng=rng)
    Stationary(atoms)
    atoms.set_constraint(FixCom())
    atoms.calc = calculator
    dyn = Langevin(atoms, timestep=timestep_fs * units.fs, temperature_K=temperature_k, friction=friction_per_fs / units.fs, rng=rng, fixcm=False)
    syms = np.asarray(atoms.get_chemical_symbols())
    original_bonds = _original_water_oh_bonds(atoms)
    n_waters = len(original_bonds)
    bond_o = np.array([pairs[0][0] for pairs in original_bonds], dtype=int) if n_waters else np.empty(0, dtype=int)
    bond_h1 = np.array([pairs[0][1] for pairs in original_bonds], dtype=int) if n_waters else np.empty(0, dtype=int)
    bond_h2 = np.array([pairs[1][1] for pairs in original_bonds], dtype=int) if n_waters else np.empty(0, dtype=int)
    production_frames = []
    oh_diagnostics = []
    oh_bad_since: int | None = None
    thermal_aborted = False
    physical_abort: str | None = None
    for step in range(total_steps + 1):
        if step > 0:
            dyn.run(1)
        if step % save_interval == 0:
            temp_now = float(atoms.get_temperature())
            if not np.isfinite(temp_now) or not np.isfinite(atoms.positions).all():
                thermal_aborted = True
                physical_abort = 'nonfinite_state'
                break
            if is_orthorhombic and len(atoms) >= 2:
                wrapped = atoms.positions % box_diag
                min_dist = float(cKDTree(wrapped, boxsize=box_diag).query(wrapped, k=2)[0][:, 1].min())
            elif len(atoms) >= 2:
                _, dmat = get_distances(atoms.positions, atoms.positions, cell=atoms.cell, pbc=atoms.pbc)
                np.fill_diagonal(dmat, np.inf)
                min_dist = float(dmat.min())
            else:
                min_dist = np.inf
            if step >= equilibration_steps and n_waters > 0:
                if is_orthorhombic:
                    v1 = atoms.positions[bond_h1] - atoms.positions[bond_o]
                    v1 -= np.round(v1 / box_diag) * box_diag
                    r1 = np.linalg.norm(v1, axis=1)
                    v2 = atoms.positions[bond_h2] - atoms.positions[bond_o]
                    v2 -= np.round(v2 / box_diag) * box_diag
                    r2 = np.linalg.norm(v2, axis=1)
                else:
                    r1 = np.array([get_distances(atoms.positions[o], atoms.positions[h], cell=atoms.cell, pbc=atoms.pbc)[1][0, 0] for o, h in zip(bond_o, bond_h1)])
                    r2 = np.array([get_distances(atoms.positions[o], atoms.positions[h], cell=atoms.cell, pbc=atoms.pbc)[1][0, 0] for o, h in zip(bond_o, bond_h2)])
                bad_mask = (r1 < 0.6) | (r1 > 1.5) | (r2 < 0.6) | (r2 > 1.5)
                bad_waters = int(np.count_nonzero(bad_mask))
                bad_frac = bad_waters / float(n_waters)
                if bad_frac > oh_diagnostic_fraction:
                    if oh_bad_since is None:
                        oh_bad_since = step
                    persist_fs = (step - oh_bad_since) * timestep_fs
                    if persist_fs >= oh_persistence_fs and (not oh_diagnostics):
                        oh_diagnostics.append({'step': int(step), 'first_observed_bad_step': int(oh_bad_since), 'observed_persistent_fs': float(persist_fs), 'bad_waters': bad_waters, 'original_water_OH_changed_fraction': float(bad_frac)})
                else:
                    oh_bad_since = None
            if temp_now > temperature_stop_k:
                thermal_aborted = True
                physical_abort = 'temperature_exceeded10000K'
                break
            if min_dist < min_pair_distance_stop_a:
                thermal_aborted = True
                physical_abort = 'atomic_contact_below0p4A'
                break
        if step >= equilibration_steps and (step - equilibration_steps) % save_interval == 0:
            production_frames.append(atoms.copy())
    out = {'steps_completed': int(step), 'thermal_aborted': thermal_aborted, 'physical_abort': physical_abort, 'OH_identity_diagnostics': oh_diagnostics, 'production_frames_saved': len(production_frames)}
    if production_frames and 'Na' in syms and ('Cl' in syms) and ('O' in syms):
        out['rdf'] = {'NaO': periodic_rdf(production_frames, species_a='Na', species_b='O', r_max=rdf_r_max, bins=rdf_bins), 'ClO': periodic_rdf(production_frames, species_a='Cl', species_b='O', r_max=rdf_r_max, bins=rdf_bins), 'OO': periodic_rdf(production_frames, species_a='O', species_b='O', r_max=rdf_r_max, bins=rdf_bins)}
    return out

def pooled_ion_force_rmse(predicted_forces_ev_a: np.ndarray, reference_forces_ev_a: np.ndarray, ion_mask: np.ndarray) -> float:
    """Compute pooled Cartesian force RMSE (eV/A) over ionic sites selected by `ion_mask`."""
    pred = np.asarray(predicted_forces_ev_a, dtype=np.float64)
    ref = np.asarray(reference_forces_ev_a, dtype=np.float64)
    mask = np.asarray(ion_mask, dtype=bool)
    if pred.shape != ref.shape or pred.ndim != 2 or pred.shape[1] != 3 or (mask.shape != (pred.shape[0],)):
        raise ValueError('Aligned [N_atoms, 3] force arrays and [N_atoms] boolean ion mask required.')
    if not np.any(mask):
        raise ValueError('Ion mask selects zero atoms.')
    return float(np.sqrt(np.mean((pred[mask] - ref[mask]) ** 2)))


def paired_bootstrap_ci(
    values_a,
    values_b=None,
    *,
    weights=None,
    cluster_ids=None,
    metric: str = "mean",
    n_draws: int = 1000,
    seed: int = 20261128,
) -> dict:
    """Compute paired frame-level or cluster-level (host / molecular-graph / composition) 95% bootstrap confidence intervals.

    Supports both unweighted / component-weighted mean contrasts (`metric='mean'`, e.g., MAE or barrier shifts)
    and pooled root-mean-square contrasts (`metric='rmse'`, where `values_a` and `values_b` hold per-frame
    sum-of-squared force errors and `weights` holds Cartesian force-component counts).
    """
    if n_draws < 1 or metric not in ("mean", "rmse"):
        raise ValueError("n_draws >= 1 and metric in ('mean', 'rmse') are required.")
    a = np.asarray(values_a, dtype=np.float64)
    if a.ndim != 1 or a.size == 0 or not np.isfinite(a).all():
        raise ValueError("values_a must be a non-empty 1D finite array.")
    b = None if values_b is None else np.asarray(values_b, dtype=np.float64)
    if b is not None and (b.shape != a.shape or not np.isfinite(b).all()):
        raise ValueError("values_b must match values_a shape and contain finite values.")
    w = np.ones_like(a) if weights is None else np.asarray(weights, dtype=np.float64)
    if w.shape != a.shape or not np.isfinite(w).all() or np.any(w < 0.0) or float(w.sum()) <= 0.0:
        raise ValueError("weights must be nonnegative finite counts with positive total.")
    if metric == "rmse" and (np.any(a < 0.0) or (b is not None and np.any(b < 0.0))):
        raise ValueError("RMSE bootstrap requires nonnegative sum-of-squared-error inputs.")

    if cluster_ids is None:
        agg_a, agg_b, agg_w = a, b, w
    else:
        if len(cluster_ids) != a.size:
            raise ValueError("cluster_ids length must match values_a.")
        order_keys: list[object] = []
        bucket_idx: dict[object, list[int]] = {}
        for idx, cid in enumerate(cluster_ids):
            if cid not in bucket_idx:
                order_keys.append(cid)
                bucket_idx[cid] = []
            bucket_idx[cid].append(idx)
        agg_a = np.array([a[bucket_idx[k]].sum() for k in order_keys], dtype=np.float64)
        agg_w = np.array([w[bucket_idx[k]].sum() for k in order_keys], dtype=np.float64)
        agg_b = None if b is None else np.array([b[bucket_idx[k]].sum() for k in order_keys], dtype=np.float64)

    n_units = int(agg_a.size)

    def _eval(sum_x: np.ndarray, sum_w: np.ndarray) -> np.ndarray:
        ratio = sum_x / sum_w
        return np.sqrt(ratio) if metric == "rmse" else ratio

    pt_a = float(_eval(np.array([agg_a.sum()]), np.array([agg_w.sum()]))[0])
    point = pt_a if agg_b is None else float(pt_a - _eval(np.array([agg_b.sum()]), np.array([agg_w.sum()]))[0])

    rng = np.random.default_rng(int(seed))
    draws = np.empty(int(n_draws), dtype=np.float64)
    for start in range(0, int(n_draws), 128):
        end = min(int(n_draws), start + 128)
        ix = rng.integers(0, n_units, size=(end - start, n_units))
        sw = agg_w[ix].sum(axis=1)
        valid = sw > 0.0
        da = np.full(end - start, np.nan, dtype=np.float64)
        da[valid] = _eval(agg_a[ix][valid].sum(axis=1), sw[valid])
        if agg_b is not None:
            db = np.full(end - start, np.nan, dtype=np.float64)
            db[valid] = _eval(agg_b[ix][valid].sum(axis=1), sw[valid])
            draws[start:end] = da - db
        else:
            draws[start:end] = da

    finite = draws[np.isfinite(draws)]
    lo, hi = (np.quantile(finite, [0.025, 0.975]).tolist() if finite.size else [None, None])
    return {
        "estimate": point,
        "ci95": [float(lo), float(hi)] if lo is not None else None,
        "resampling_units": n_units,
        "bootstrap_draws": int(n_draws),
        "finite_bootstrap_draws": int(finite.size),
        "ci95_excludes_zero": bool(lo > 0.0 or hi < 0.0) if lo is not None else None,
    }


def evaluate_phonopy_supercell_crystal(
    unitcell_or_phonopy,
    calculator=None,
    *,
    supercell_matrix=None,
    primitive_matrix="auto",
    displacement_distance_a: float = 0.01,
    displaced_forces: np.ndarray | None = None,
    mesh: tuple[int, int, int] = (16, 16, 16),
    temperature_k: float = 300.0,
    imaginary_tolerance_thz: float = 0.1,
) -> dict:
    """Parameterize Phonopy harmonic force constants from displaced supercell forces (without MLIP Born charge prediction),
    evaluate a 16x16x16 q-mesh and mass-projected Gamma modes, and compute 300 K vibrational Helmholtz free energy when admissible.
    """
    from ase import Atoms
    from phonopy import Phonopy
    from phonopy.structure.atoms import PhonopyAtoms

    if isinstance(unitcell_or_phonopy, Phonopy):
        ph = Phonopy(
            unitcell_or_phonopy.unitcell,
            unitcell_or_phonopy.supercell_matrix,
            primitive_matrix=unitcell_or_phonopy.primitive_matrix,
        )
    else:
        if supercell_matrix is None:
            raise ValueError("supercell_matrix is required when passing an ASE or PhonopyAtoms unitcell.")
        if isinstance(unitcell_or_phonopy, PhonopyAtoms):
            uc = unitcell_or_phonopy
        else:
            uc = PhonopyAtoms(
                symbols=list(unitcell_or_phonopy.get_chemical_symbols()),
                cell=np.asarray(unitcell_or_phonopy.cell.array, dtype=np.float64),
                scaled_positions=np.asarray(unitcell_or_phonopy.get_scaled_positions(), dtype=np.float64),
            )
        ph = Phonopy(uc, supercell_matrix=np.asarray(supercell_matrix, dtype=int), primitive_matrix=primitive_matrix)

    ph.generate_displacements(distance=float(displacement_distance_a))
    if displaced_forces is None:
        if calculator is None:
            raise ValueError("Either an ASE calculator or precomputed displaced_forces must be supplied.")
        force_sets = []
        for sc in ph.supercells_with_displacements:
            at = Atoms(symbols=list(sc.symbols), positions=np.asarray(sc.positions, dtype=np.float64), cell=np.asarray(sc.cell, dtype=np.float64), pbc=True)
            at.calc = calculator
            f_raw = np.asarray(at.get_forces(), dtype=np.float64)
            force_sets.append(f_raw - f_raw.mean(axis=0, keepdims=True))
        ph.forces = np.asarray(force_sets, dtype=np.float64)
    else:
        f_arr = np.asarray(displaced_forces, dtype=np.float64)
        ph.forces = f_arr - f_arr.mean(axis=1, keepdims=True)

    ph.produce_force_constants()
    ph.run_mesh(list(mesh), is_mesh_symmetry=False)
    mesh_freqs = np.asarray(ph.get_mesh_dict()["frequencies"], dtype=np.float64)
    ph.run_qpoints([[0.0, 0.0, 0.0]], with_eigenvectors=True)
    qp_dict = ph.get_qpoints_dict()
    gamma_freqs = np.asarray(qp_dict["frequencies"][0], dtype=np.float64)
    gamma_eigvecs = np.asarray(qp_dict["eigenvectors"][0])
    prim_masses = np.asarray(ph.primitive.masses, dtype=np.float64)

    stab = evaluate_harmonic_phonon_stability(
        mesh_freqs,
        gamma_freqs,
        gamma_eigvecs,
        prim_masses,
        imaginary_tolerance_thz=imaginary_tolerance_thz,
    )
    free_energy_mev = None
    if bool(np.all(mesh_freqs > 0.0)):
        try:
            free_energy_mev = bose_einstein_vibrational_helmholtz_mev_atom(
                mesh_freqs,
                len(prim_masses),
                temperature_k=temperature_k,
                gamma_frequencies_thz=gamma_freqs,
                gamma_eigenvectors=gamma_eigvecs,
                primitive_masses=prim_masses,
            )
        except ValueError:
            free_energy_mev = None

    return {
        **stab,
        "mesh": list(mesh),
        "n_qpoints": int(mesh_freqs.shape[0]),
        "n_primitive_atoms": int(len(prim_masses)),
        "n_displacements": int(len(ph.supercells_with_displacements)),
        "helmholtz_free_energy_300K_meV_atom": free_energy_mev,
    }
