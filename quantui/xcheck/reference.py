"""Independent backend recipes for the cross-check (M-XCHECK, DEC-032).

Every function here computes a quantity with the backend's public API only:
PySCF, NumPy and the case data in :mod:`quantui.xcheck.cases`. Nothing else
from QuantUI may be imported (``tests/test_xcheck.py`` enforces this), so a
bug in QuantUI's own wrappers cannot also be in the reference.

The recipes encode what each method and quantity *should* mean (the literature
definition of the functional, the standard formulas for IR intensities and
rotatory strengths), written separately from QuantUI's implementation of the
same thing. Settings QuantUI declares in a result (density fitting, solvent)
are taken from the result and applied here the plain PySCF way.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

# Method name -> PySCF/LibXC functional. Literature definitions:
# PBE0 = PBE1PBE (25 % HF exchange); M06-2X; CAM-B3LYP (Yanai 2004);
# wB97X-D3(BJ) = PySCF's own 'wb97x-d3bj' (wB97X-V without VV10, plus
# D3(BJ); needs pyscf-dispersion), an independent route to the functional
# QuantUI assembles from parts; HSE06 = HSE with omega = 0.11; PBE-D3 = PBE (+ D3, not applied
# here: no D3 backend is required by the reference).
_FUNCTIONALS: Dict[str, str] = {
    "B3LYP": "b3lyp",
    "PBE": "pbe",
    "PBE0": "pbe0",
    "M06-2X": "m062x",
    "M06-L": "m06l",
    "wB97X-D3(BJ)": "wb97x-d3bj",
    "CAM-B3LYP": "camb3lyp",
    "HSE06": "hse06",
    "PBE-D3": "pbe",
}
_HF_LIKE = {"RHF", "UHF", "MP2", "CCSD", "CCSD(T)"}

CONV_TOL = 1e-11


def _nist() -> Any:
    from pyscf.data import nist

    return nist


def build_mol(
    atoms: Sequence[str],
    coords: Sequence[Sequence[float]],
    basis: str,
    charge: int = 0,
    multiplicity: int = 1,
) -> Any:
    """A PySCF ``Mole`` from Ångström coordinates."""
    from pyscf import gto

    return gto.M(
        atom=[(a, tuple(float(x) for x in c)) for a, c in zip(atoms, coords)],
        basis=basis,
        charge=int(charge),
        spin=int(multiplicity) - 1,
        unit="Angstrom",
        verbose=0,
    )


def expected_variant(method: str, multiplicity: int) -> str:
    """The SCF class a method should dispatch to for this multiplicity.

    RHF/post-HF on an open shell -> ROHF (PySCF's ``scf.RHF`` factory);
    UHF -> UHF always; DFT -> RKS for singlets, UKS otherwise.
    """
    m = method.upper()
    open_shell = int(multiplicity) != 1
    if m == "UHF":
        return "UHF"
    if method in _FUNCTIONALS:
        return "UKS" if open_shell else "RKS"
    return "ROHF" if open_shell else "RHF"


def build_scf(
    mol: Any,
    method: str,
    *,
    solvent_eps: Optional[float] = None,
    density_fit: bool = False,
) -> Any:
    """An unconverged SCF object for *method* (see :func:`expected_variant`)."""
    from pyscf import dft, scf

    variant = expected_variant(method, mol.spin + 1)
    if variant == "UHF":
        mf = scf.UHF(mol)
    elif variant in ("RHF", "ROHF"):
        mf = scf.RHF(mol)  # ROHF for an open shell
    elif variant == "RKS":
        mf = dft.RKS(mol)
        mf.xc = _FUNCTIONALS[method]
    else:
        mf = dft.UKS(mol)
        mf.xc = _FUNCTIONALS[method]
    mf.conv_tol = CONV_TOL
    mf.max_cycle = 300
    mf.verbose = 0
    if density_fit:
        mf = mf.density_fit()
    if solvent_eps is not None:
        mf = mf.PCM()
        mf.with_solvent.method = "C-PCM"
        mf.with_solvent.eps = float(solvent_eps)
    return mf


def variant_name(mf: Any) -> str:
    """RHF / ROHF / UHF / RKS / UKS for a (possibly wrapped) SCF object."""
    from pyscf import dft, scf

    if isinstance(mf, dft.uks.UKS):
        return "UKS"
    if isinstance(mf, dft.rks.RKS):
        return "RKS"
    if isinstance(mf, scf.uhf.UHF):
        return "UHF"
    if isinstance(mf, scf.rohf.ROHF):
        return "ROHF"
    return "RHF"


def _gap_ev(mf: Any) -> Optional[float]:
    """Frontier HOMO-LUMO gap in eV.

    Restricted: lowest empty minus highest occupied orbital (for ROHF the
    singly occupied orbital counts as occupied). Unrestricted: the same
    across both spin channels together (highest occupied of either spin to
    lowest empty of either spin), except for a one-electron system, whose
    empty spin channel has no two-electron potential and is ignored.
    """
    e = np.asarray(mf.mo_energy, dtype=float)
    occ = np.asarray(mf.mo_occ, dtype=float)
    if e.ndim == 1:
        e, occ = e[None, :], occ[None, :]
    elif occ.sum() <= 1.0 + 1e-8:
        keep = [k for k in range(e.shape[0]) if (occ[k] > 0).any()]
        e, occ = e[keep], occ[keep]
    occupied = np.concatenate([ek[ok > 0] for ek, ok in zip(e, occ)])
    virtual = np.concatenate([ek[ok == 0] for ek, ok in zip(e, occ)])
    if occupied.size == 0 or virtual.size == 0:
        return None
    return float((virtual.min() - occupied.max()) * _nist().HARTREE2EV)


def npa_charges(mf: Any) -> List[float]:
    """Natural charges from PySCF's natural atomic orbitals.

    With ``C`` the AO->NAO coefficients (orthonormal in the AO metric ``S``),
    the NAO-basis density is ``C^T S P S C``; atom populations are sums of its
    diagonal over each atom's NAOs. Charge = nuclear charge (ECP-reduced) -
    population.
    """
    from pyscf.lo import nao

    mol = mf.mol
    c = nao.nao(mol, mf)
    s = mol.intor_symmetric("int1e_ovlp")
    dm = mf.make_rdm1()
    if np.asarray(dm).ndim == 3:
        dm = dm[0] + dm[1]
    p_nao = c.T @ s @ dm @ s @ c
    pop = np.diag(p_nao)
    charges = []
    for ia, (_, _, p0, p1) in enumerate(mol.aoslice_by_atom()):
        charges.append(float(mol.atom_charge(ia) - pop[p0:p1].sum()))
    return charges


def _post_hf(mf: Any, method: str) -> float:
    """Total energy for MP2 / CCSD / CCSD(T) on a converged reference."""
    m = method.upper()
    if m == "MP2":
        from pyscf import mp

        pt = mp.MP2(mf)
        pt.verbose = 0
        e_corr, _ = pt.kernel()
        return float(mf.e_tot + e_corr)
    from pyscf import cc

    mycc = cc.CCSD(mf)
    mycc.verbose = 0
    mycc.conv_tol = 1e-9
    mycc.kernel()
    total = float(mycc.e_tot)
    if m == "CCSD(T)":
        total += float(mycc.ccsd_t())
    return total


def single_point(
    atoms: Sequence[str],
    coords: Sequence[Sequence[float]],
    method: str,
    basis: str,
    charge: int = 0,
    multiplicity: int = 1,
    *,
    solvent_eps: Optional[float] = None,
    density_fit: bool = False,
) -> Dict[str, Any]:
    """Ground-state quantities for one geometry."""
    mol = build_mol(atoms, coords, basis, charge, multiplicity)
    mf = build_scf(mol, method, solvent_eps=solvent_eps, density_fit=density_fit)
    mf.kernel()
    if not mf.converged:
        raise RuntimeError(f"reference SCF did not converge ({method}/{basis})")
    out: Dict[str, Any] = {
        "scf_variant": variant_name(mf),
        "energy_hartree": float(mf.e_tot),
        "homo_lumo_gap_ev": _gap_ev(mf),
        "mulliken_charges": [float(q) for q in mf.mulliken_pop(verbose=0)[1]],
        "dipole_vector_debye": [
            float(x) for x in mf.dip_moment(unit="Debye", verbose=0)
        ],
    }
    out["dipole_moment_debye"] = float(np.linalg.norm(out["dipole_vector_debye"]))
    if out["scf_variant"] in ("UHF", "UKS", "ROHF"):
        out["spin_square"] = float(mf.spin_square()[0])
    try:
        out["npa_charges"] = npa_charges(mf)
    except Exception as exc:  # noqa: BLE001 — report, don't abort the case
        out["npa_charges"] = None
        out["_npa_error"] = str(exc)
    if method.upper() in ("MP2", "CCSD", "CCSD(T)"):
        out["energy_hartree"] = _post_hf(mf, method)
    out["_mf"] = mf
    return out


def spin_polarized_energy(
    atoms: Sequence[str],
    coords: Sequence[Sequence[float]],
    method: str,
    basis: str,
) -> Dict[str, Any]:
    """Lowest unrestricted solution of a closed-shell molecule.

    Starts UHF/UKS from the restricted orbitals with HOMO and LUMO mixed by
    +45 degrees for alpha and -45 degrees for beta (the textbook way to break
    spin symmetry), then converges.
    """
    from pyscf import dft, scf

    mol = build_mol(atoms, coords, basis)
    mf_r = build_scf(mol, method)
    mf_r.kernel()
    c = np.asarray(mf_r.mo_coeff)
    nocc = int((np.asarray(mf_r.mo_occ) > 0).sum())
    h, lu = c[:, nocc - 1].copy(), c[:, nocc].copy()
    s = 1.0 / math.sqrt(2.0)
    ca, cb = c.copy(), c.copy()
    ca[:, nocc - 1], ca[:, nocc] = s * (h + lu), s * (-h + lu)
    cb[:, nocc - 1], cb[:, nocc] = s * (h - lu), s * (h + lu)
    if method in _FUNCTIONALS:
        mf_u = dft.UKS(mol)
        mf_u.xc = _FUNCTIONALS[method]
    else:
        mf_u = scf.UHF(mol)
    mf_u.conv_tol = CONV_TOL
    mf_u.verbose = 0
    occ = (np.asarray(mf_r.mo_occ) > 0).astype(float)
    mf_u.kernel(mf_u.make_rdm1((ca, cb), (occ, occ)))
    return {
        "restricted_energy_hartree": float(mf_r.e_tot),
        "unrestricted_energy_hartree": float(mf_u.e_tot),
        "unrestricted_spin_square": float(mf_u.spin_square()[0]),
    }


# ---------------------------------------------------------------------------
# Frequencies, IR intensities, thermochemistry
# ---------------------------------------------------------------------------


def _signed_wavenumbers(freq: Any) -> List[float]:
    """Real -> positive, imaginary -> negative (the usual display convention)."""
    out = []
    for f in np.asarray(freq).ravel():
        c = complex(f)
        out.append(float(c.real) if abs(c.imag) <= abs(c.real) else -abs(c.imag))
    return out


def _dipole_au(mf: Any) -> np.ndarray:
    mu: np.ndarray = np.asarray(mf.dip_moment(unit="AU", verbose=0), dtype=float)
    return mu


def dipole_derivatives(
    atoms: Sequence[str],
    coords: Sequence[Sequence[float]],
    method: str,
    basis: str,
    charge: int,
    multiplicity: int,
    step_bohr: float = 2e-3,
) -> np.ndarray:
    """d(mu)/d(x) by central differences, shape (3N, 3), au (e)."""
    bohr = _nist().BOHR  # Å per bohr
    x0 = np.asarray(coords, dtype=float)
    natm = len(atoms)
    out: np.ndarray = np.zeros((3 * natm, 3))
    dm0 = None
    for i in range(natm):
        for a in range(3):
            mus = []
            for sgn in (+1.0, -1.0):
                x = x0.copy()
                x[i, a] += sgn * step_bohr * bohr
                mol = build_mol(atoms, x, basis, charge, multiplicity)
                mf = build_scf(mol, method)
                mf.kernel(dm0) if dm0 is not None else mf.kernel()
                if dm0 is None:
                    dm0 = mf.make_rdm1()
                mus.append(_dipole_au(mf))
            out[3 * i + a] = (mus[0] - mus[1]) / (2.0 * step_bohr)
    return out


def ir_intensity_km_mol(dmu_dx: np.ndarray, norm_modes: np.ndarray) -> List[float]:
    """IR intensities (km/mol) from Cartesian dipole derivatives.

    ``norm_modes``: (n_modes, natm, 3) Cartesian displacements per unit
    mass-weighted normal coordinate (amu^-1/2), as PySCF's
    ``harmonic_analysis`` returns them. I = N_A / (12 eps0 c^2) |dmu/dQ|^2,
    which for dmu/dQ in e·amu^-1/2 is ~974.9 km/mol.
    """
    nist = _nist()
    e = nist.E_CHARGE
    amu = nist.ATOMIC_MASS
    eps0 = 8.8541878128e-12
    c = nist.LIGHT_SPEED_SI
    factor_m_mol = nist.AVOGADRO / (12.0 * eps0 * c**2) * e**2 / amu
    factor_km_mol = factor_m_mol / 1000.0
    out = []
    for mode in norm_modes:
        dmu_dq = mode.reshape(-1) @ dmu_dx  # e per amu^1/2 (bohr cancels)
        out.append(float(factor_km_mol * float(dmu_dq @ dmu_dq)))
    return out


def frequency(
    atoms: Sequence[str],
    coords: Sequence[Sequence[float]],
    method: str,
    basis: str,
    charge: int = 0,
    multiplicity: int = 1,
    *,
    temperature_k: float = 298.15,
    pressure_atm: float = 1.0,
    with_ir: bool = True,
) -> Dict[str, Any]:
    """Harmonic frequencies, IR intensities and thermochemistry."""
    from pyscf.hessian import thermo

    mol = build_mol(atoms, coords, basis, charge, multiplicity)
    mf = build_scf(mol, method)
    mf.kernel()
    if not mf.converged:
        raise RuntimeError("reference SCF did not converge")
    hess = mf.Hessian().kernel()
    ha = thermo.harmonic_analysis(mol, hess)
    out: Dict[str, Any] = {
        "energy_hartree": float(mf.e_tot),
        "frequencies_cm1": _signed_wavenumbers(ha["freq_wavenumber"]),
    }
    tout = thermo.thermo(mf, ha["freq_au"], temperature_k, pressure_atm * 101325.0)

    def val(key: str) -> float:
        v = tout[key]
        return float(v[0] if isinstance(v, (tuple, list)) else v)

    eh_to_jmol = _nist().HARTREE2J * _nist().AVOGADRO
    out["zpve_hartree"] = val("ZPE")
    out["H_hartree"] = val("H_tot")
    out["S_jmol"] = val("S_tot") * eh_to_jmol
    out["G_hartree"] = val("G_tot")
    out["symmetry_number"] = int(round(val("sym_number")))
    out["temperature_k"] = temperature_k
    if with_ir:
        dmu = dipole_derivatives(atoms, coords, method, basis, charge, multiplicity)
        out["ir_intensities"] = ir_intensity_km_mol(dmu, np.asarray(ha["norm_mode"]))
    return out


def entropy_sigma_shift_jmol(sigma_from: int, sigma_to: int) -> float:
    """S(sigma_to) - S(sigma_from) in J/(mol K): -R ln(sigma_to / sigma_from)."""
    nist = _nist()
    r = nist.BOLTZMANN * nist.AVOGADRO
    return float(-r * math.log(sigma_to / sigma_from))


# ---------------------------------------------------------------------------
# Geometry optimization: is QuantUI's final geometry a backend stationary point?
# ---------------------------------------------------------------------------


def stationary_point(
    atoms: Sequence[str],
    coords: Sequence[Sequence[float]],
    method: str,
    basis: str,
    charge: int = 0,
    multiplicity: int = 1,
    *,
    density_fit: bool = False,
) -> Dict[str, Any]:
    """Energy and the largest per-atom gradient norm (Eh/bohr) at *coords*."""
    mol = build_mol(atoms, coords, basis, charge, multiplicity)
    mf = build_scf(mol, method, density_fit=density_fit)
    mf.kernel()
    g = np.asarray(mf.nuc_grad_method().kernel())
    return {
        "energy_hartree": float(mf.e_tot),
        "max_gradient_hartree_bohr": float(np.linalg.norm(g, axis=1).max()),
    }


def fmax_ev_ang_to_hartree_bohr(fmax: float) -> float:
    nist = _nist()
    return float(float(fmax) * nist.BOHR / nist.HARTREE2EV)


# ---------------------------------------------------------------------------
# Point group from coordinates alone (NumPy): symmetry-element search
# ---------------------------------------------------------------------------


#: Two directions count as perpendicular / parallel within about 0.6 degrees.
_PERP_COS = 1e-2
_PARALLEL_COS = 1.0 - 5e-5


def _unit(v: np.ndarray) -> Optional[np.ndarray]:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-6 else None


def _rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    k = np.array(
        [[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]]
    )
    rot: np.ndarray = (
        np.eye(3) + math.sin(angle) * k + (1.0 - math.cos(angle)) * (k @ k)
    )
    return rot


def point_group_numpy(
    atoms: Sequence[str], coords: Sequence[Sequence[float]], tol: float = 1e-3
) -> str:
    """Schoenflies point group (PySCF spelling: ``Coov``, ``Dooh``) of a
    geometry, from its symmetry elements.

    An operation is a symmetry element when it maps every atom onto an atom
    of the same element within *tol* (Å), about the centroid of all atoms
    (fixed by every operation). Candidate axes and mirror normals: the
    principal axes of the unweighted inertia tensor, atom positions, sums and
    differences of same-element positions, and cross products of positions.
    Proper axes up to C8 are tested; the group follows the usual flow chart
    (linear, cubic/icosahedral, Dn*, Cn*, S2n, Cs, Ci, C1).
    """
    syms = [str(a).strip().capitalize() for a in atoms]
    r = np.asarray(coords, dtype=float).reshape(-1, 3)
    if len(r) == 1:
        return "SO3"
    r = r - r.mean(axis=0)

    def maps(m: np.ndarray) -> bool:
        moved = r @ m.T
        for i, s in enumerate(syms):
            same = r[[j for j, t in enumerate(syms) if t == s]]
            if np.linalg.norm(same - moved[i], axis=1).min() > tol:
                return False
        return True

    inversion = maps(-np.eye(3))
    # Linear: every atom on one line through the centroid.
    _u, _s, vt = np.linalg.svd(r)
    line = vt[0]
    if np.linalg.norm(r - np.outer(r @ line, line), axis=1).max() <= tol:
        return "Dooh" if inversion else "Coov"

    cands: List[np.ndarray] = []

    def add(v: np.ndarray) -> None:
        u = _unit(v)
        if u is not None and not any(abs(float(u @ c)) > _PARALLEL_COS for c in cands):
            cands.append(u)

    # Atom-derived directions first: at a symmetric geometry they lie exactly
    # on the axes and mirror normals. The inertia eigenvectors come last, for
    # axes no atom pair spans. Within a degenerate eigenvalue (any symmetric
    # top: NH3, CH3Cl) eigh's vectors are arbitrary and LAPACK-dependent; one
    # landing within the parallel tolerance of a true mirror normal used to
    # be added first and then shadow it, so that mirror was missed (C3v read
    # as C3 on macOS / Accelerate only).
    for i in range(len(r)):
        add(r[i])
        for j in range(i + 1, len(r)):
            add(np.cross(r[i], r[j]))
            if syms[i] == syms[j]:
                add(r[i] + r[j])
                add(r[i] - r[j])
    inertia = (r**2).sum() * np.eye(3) - r.T @ r
    for v in np.linalg.eigh(inertia)[1].T:
        add(v)

    order = {}
    for k, u in enumerate(cands):
        n_max = max(
            (n for n in range(2, 9) if maps(_rotation(u, 2.0 * math.pi / n))),
            default=1,
        )
        if n_max > 1:
            order[k] = n_max
    mirrors = [u for u in cands if maps(np.eye(3) - 2.0 * np.outer(u, u))]

    high = [k for k, n in order.items() if n >= 3]
    if len(high) >= 2:
        if any(order[k] == 5 for k in high):
            return "Ih" if inversion else "I"
        if any(order[k] == 4 for k in high):
            return "Oh" if inversion else "O"
        if inversion:
            return "Th"
        return "Td" if mirrors else "T"
    if not order:
        if mirrors:
            return "Cs"
        return "Ci" if inversion else "C1"

    def containing(u: np.ndarray) -> int:
        return sum(1 for m in mirrors if abs(float(m @ u)) < _PERP_COS)

    principal_k = max(order, key=lambda k: (order[k], containing(cands[k])))
    z = cands[principal_k]
    n = order[principal_k]
    sigma_h = any(abs(float(m @ z)) > _PARALLEL_COS for m in mirrors)
    sigma_v = containing(z)
    perp_c2 = sum(
        1 for k in order if k != principal_k and abs(float(cands[k] @ z)) < _PERP_COS
    )
    if perp_c2 >= n:
        if sigma_h:
            return f"D{n}h"
        return f"D{n}d" if sigma_v >= n else f"D{n}"
    if sigma_h:
        return f"C{n}h"
    if sigma_v >= n:
        return f"C{n}v"
    s2n = (np.eye(3) - 2.0 * np.outer(z, z)) @ _rotation(z, math.pi / n)
    if maps(s2n):
        return f"S{2 * n}"
    return f"C{n}"


# ---------------------------------------------------------------------------
# TD-DFT: excitation energies, oscillator strengths, rotatory strengths
# ---------------------------------------------------------------------------


def rotatory_strength_au_to_cgs40() -> float:
    """Atomic units of R (with m = -L/2) -> 10^-40 esu^2 cm^2.

    One atomic unit is e^2 a0 hbar / (m_e c) in CGS-esu units (~471.44).
    """
    e_esu = 4.803204712570263e-10
    a0_cm = _nist().BOHR * 1e-8
    hbar = 1.054571817e-27  # erg s
    m_e = 9.1093837015e-28  # g
    c = 2.99792458e10  # cm/s
    return float(e_esu**2 * a0_cm * hbar / (m_e * c) / 1e-40)


def tddft(
    atoms: Sequence[str],
    coords: Sequence[Sequence[float]],
    method: str,
    basis: str,
    nstates: int,
    charge: int = 0,
    multiplicity: int = 1,
) -> Dict[str, Any]:
    """Singlet excitations of a closed-shell molecule (full TDDFT / TDHF).

    Transition moments are built here from the X, Y amplitudes and AO
    integrals rather than PySCF's helpers; the oscillator strength from them
    is checked against PySCF's own ``oscillator_strength`` to pin the
    normalisation. For a restricted reference PySCF normalises
    X·X - Y·Y = 1/2, so <0|O|n> = 2 sum_ia (X ± Y)_ia <i|O|a>.
    """
    mol = build_mol(atoms, coords, basis, charge, multiplicity)
    mf = build_scf(mol, method)
    mf.kernel()
    if method.upper() in ("RHF", "UHF"):
        td = mf.TDHF()
    else:
        td = mf.TDDFT()
    # The Davidson solver converges to the roots its start vectors reach, so
    # asking for exactly n states can skip low ones. Solve for plenty more
    # and keep the lowest n: this is the reference for "the lowest n".
    td.nstates = int(nstates) + 10
    td.conv_tol = 1e-9
    td.verbose = 0
    td.kernel()
    keep = np.argsort(np.asarray(td.e, dtype=float))[: int(nstates)]
    omega = np.asarray(td.e, dtype=float)[keep]
    hartree_ev = _nist().HARTREE2EV
    f_all = np.asarray(td.oscillator_strength(gauge="length"), dtype=float)
    out: Dict[str, Any] = {
        "energy_hartree": float(mf.e_tot),
        "excitation_energies_ev": [float(w * hartree_ev) for w in omega],
        "oscillator_strengths": [float(v) for v in f_all[keep]],
    }
    if np.asarray(mf.mo_occ).ndim != 1:
        return out  # open shell: the closed-shell moment formulas below do not apply
    occ = mf.mo_occ > 0
    orbo = mf.mo_coeff[:, occ]
    orbv = mf.mo_coeff[:, ~occ]
    with mol.with_common_orig((0.0, 0.0, 0.0)):
        r_ao = mol.intor_symmetric("int1e_r", comp=3)
        nabla_ao = -mol.intor("int1e_ipovlp", comp=3)  # <mu|d/dx|nu>
        rxnabla_ao = mol.intor("int1e_cg_irxp", comp=3)  # <mu|r x nabla|nu>

    def mo_block(ints: np.ndarray) -> np.ndarray:
        blk: np.ndarray = np.einsum("xpq,pi,qa->xia", ints, orbo, orbv)
        return blk

    r_ia, p_ia, l_ia = mo_block(r_ao), mo_block(nabla_ao), mo_block(rxnabla_ao)
    f_own, r_vel = [], []
    for k, idx in enumerate(keep):
        x, y = td.xy[idx]
        d = 2.0 * np.einsum("xia,ia->x", r_ia, x + y)
        p = 2.0 * np.einsum("xia,ia->x", p_ia, x - y)
        g = 2.0 * np.einsum("xia,ia->x", l_ia, x - y)
        f_own.append(2.0 / 3.0 * omega[k] * float(d @ d))
        r_vel.append(float(p @ g) / (2.0 * omega[k]))
    conv = rotatory_strength_au_to_cgs40()
    out["_oscillator_strengths_own"] = f_own
    out["rotatory_strengths_velocity"] = [r * conv for r in r_vel]
    return out


# ---------------------------------------------------------------------------
# NMR
# ---------------------------------------------------------------------------


def nmr(
    atoms: Sequence[str],
    coords: Sequence[Sequence[float]],
    method: str,
    basis: str,
    charge: int = 0,
    multiplicity: int = 1,
) -> Dict[str, Any]:
    """GIAO isotropic shieldings (ppm) from ``pyscf.prop.nmr``."""
    from pyscf.prop import nmr as pnmr

    mol = build_mol(atoms, coords, basis, charge, multiplicity)
    mf = build_scf(mol, method)
    mf.kernel()
    variant = variant_name(mf)
    driver = {"RHF": pnmr.RHF, "RKS": pnmr.RKS}.get(variant)
    if driver is None:
        raise RuntimeError(f"reference NMR supports closed-shell only ({variant})")
    tensors = np.asarray(driver(mf).kernel())
    iso = [float(np.trace(t) / 3.0) for t in tensors]
    return {"energy_hartree": float(mf.e_tot), "shielding_iso_ppm": iso}


# ---------------------------------------------------------------------------
# Relaxed scans: energy and constrained coordinates at each saved geometry
# ---------------------------------------------------------------------------


def internal_coordinate(
    coords: Sequence[Sequence[float]], atoms: Sequence[int]
) -> float:
    """Bond (Å), angle or dihedral (degrees) from Cartesian coordinates.

    2 atoms: distance. 3 atoms: the angle at the middle atom. 4 atoms: the
    IUPAC dihedral a-b-c-d in (-180°, 180°], from the two plane normals.
    """
    x = np.asarray(coords, dtype=float)[list(atoms)]
    if len(atoms) == 2:
        return float(np.linalg.norm(x[1] - x[0]))
    if len(atoms) == 3:
        u, v = x[0] - x[1], x[2] - x[1]
        c = float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))
        return math.degrees(math.acos(max(-1.0, min(1.0, c))))
    b0, b1, b2 = x[0] - x[1], x[2] - x[1], x[3] - x[2]
    n1 = np.cross(b0, b1)
    n2 = np.cross(b1, b2)
    m = np.cross(n1, b1 / np.linalg.norm(b1))
    return math.degrees(math.atan2(float(m @ n2), float(n1 @ n2)))


def scan_points(
    atoms: Sequence[str],
    frames: Sequence[Sequence[Sequence[float]]],
    method: str,
    basis: str,
    charge: int = 0,
    multiplicity: int = 1,
) -> Dict[str, Any]:
    """Backend energy (Eh) at each given geometry (Å)."""
    energies: List[float] = []
    dm0 = None
    for coords in frames:
        mol = build_mol(atoms, coords, basis, charge, multiplicity)
        mf = build_scf(mol, method)
        mf.kernel(dm0) if dm0 is not None else mf.kernel()
        if not mf.converged:
            raise RuntimeError("reference SCF did not converge at a scan point")
        dm0 = mf.make_rdm1()
        energies.append(float(mf.e_tot))
    return {"scan_energies_hartree": energies}


# ---------------------------------------------------------------------------
# NMR spin-spin coupling constants
# ---------------------------------------------------------------------------


def spin_spin_couplings(
    atoms: Sequence[str],
    coords: Sequence[Sequence[float]],
    method: str,
    basis: str,
    charge: int = 0,
    multiplicity: int = 1,
    elements: Sequence[str] = ("H", "C"),
) -> Dict[str, Any]:
    """Isotropic J (Hz) for every pair of the given elements.

    ``pyscf.prop.ssc`` with the full non-relativistic operator (FC + SD,
    PSO, DSO; ``with_fcsd``), coupled-perturbed equations converged to 1e-9.
    The reduced coupling K from the kernel (atomic units) is turned into J
    with the nuclear magneton and each nucleus' g factor (PySCF's default
    isotope: 1H, 13C): J = K * (Eh/h) * (m_e / 2 m_p)^2 * g_i * g_j.
    Returns pairs as ``"i-j"`` (0-based, i < j) in that order.
    """
    from pyscf.data.gyro import get_nuc_g_factor
    from pyscf.prop import ssc

    mol = build_mol(atoms, coords, basis, charge, multiplicity)
    mf = build_scf(mol, method)
    mf.kernel()
    if variant_name(mf) not in ("RHF", "RKS"):
        raise RuntimeError("reference SSC supports closed-shell only")
    idx = [k for k, a in enumerate(atoms) if a in elements]
    pairs = [(i, j) for n, i in enumerate(idx) for j in idx[:n]]
    obj = ssc.RHF(mf)
    obj.nuc_pair = pairs
    obj.with_fcsd = True
    obj.cphf = True
    obj.max_cycle_cphf = 50
    obj.conv_tol = 1e-9
    obj.verbose = 0
    e11 = np.asarray(obj.kernel())
    nist = _nist()
    unit = nist.HARTREE2J / nist.PLANCK * (0.5 * nist.E_MASS / nist.PROTON_MASS) ** 2
    out: Dict[str, float] = {}
    for k, (i, j) in enumerate(pairs):
        g = get_nuc_g_factor(atoms[i]) * get_nuc_g_factor(atoms[j])
        key = f"{min(i, j)}-{max(i, j)}"
        out[key] = float(unit * g * np.trace(e11[k]) / 3.0)
    ordered = sorted(out, key=lambda s: tuple(int(x) for x in s.split("-")))
    return {"pairs": ordered, "j_hz": [out[k] for k in ordered]}
