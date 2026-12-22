"""
TD-DFT excited-state calculation using PySCF.

Computes vertical excitation energies and oscillator strengths using
time-dependent density functional theory (TD-DFT).  For Hartree-Fock
methods (RHF/UHF), falls back to full TDHF (the random-phase
approximation, RPA — ``mf.TDHF()``) and notes this in the output.

TDHF is NOT the same method as CIS. Full
TDHF/RPA includes the excitation/de-excitation (A/B block) coupling that
the Tamm-Dancoff approximation (TDA) drops; CIS is HF's TDA. This module
calls ``mf.TDHF()`` (full RPA), so its labels say TDHF/RPA rather than
CIS. See PySCF's own discussion of the distinction:
https://pyscf.org/user/tddft.html

Platform notes
--------------
Requires PySCF — Linux / macOS / WSL only.

Educational value
-----------------
* Students see which wavelengths a molecule absorbs (UV-Vis spectrum).
* Oscillator strengths indicate which transitions are optically allowed
  (bright, f > ~0.01) versus dark (f ≈ 0).
* Teaches the connection between electronic structure and spectroscopy.
* Comparing TD-DFT results for different functionals shows how the
  choice of functional affects excitation energies.

Typical usage
-------------
>>> from quantui.tddft_calc import run_tddft_calc
>>> result = run_tddft_calc(molecule, method="B3LYP", basis="6-31G")
>>> for e, f in zip(result.excitation_energies_ev, result.oscillator_strengths):
...     print(f"  E = {e:.3f} eV,  f = {f:.4f}")
"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass, field
from typing import IO, Any, Dict, List, Optional

from .molecule import Molecule
from .session_calc import HARTREE_TO_EV

logger = logging.getLogger(__name__)

# Planck × speed of light in eV·nm  (h·c = 1239.84 eV·nm)
_EV_TO_NM: float = 1239.84193

# One atomic unit of rotatory strength, expressed in the conventional ECD unit
# of 10⁻⁴⁰ esu²·cm² (= 10⁻⁴⁰ erg·cm³, "10⁻⁴⁰ cgs"). In atomic units the
# electric dipole unit is e·a₀ and the magnetic dipole unit is eħ/(m_e·c)
# (= 2 μ_B), so with μ = −r and m = −½L (L in units of ħ):
#   e·a₀ · eħ/(m_e·c) = 4.80320e-10 esu · 0.529177e-8 cm · 1.85480e-20 erg/G
#                     = 4.71444e-38 esu²·cm²  →  471.44 × 10⁻⁴⁰ cgs.
# (CODATA 2018 constants; the oft-quoted "235.7" factor is half this and goes
# with an atomic-unit R defined from L rather than ½L.)
ROTATORY_AU_TO_1E40_CGS: float = 471.443648


def rotatory_strengths(td: Any) -> tuple[List[float], List[float]]:
    """Rotatory strengths of the solved excited states of a PySCF TD object.

    The rotatory strength of the transition 0 → n (Rosenfeld) is

        R_n = Im( ⟨0|μ|n⟩ · ⟨n|m|0⟩ ),   μ = −Σ r_i,  m = −½ Σ L_i  (a.u.).

    With real wavefunctions this is R_n = ½ d·g, where d = ⟨0|r|n⟩ and
    g = ⟨0|r×∇|n⟩. Two gauges are returned:

    * **velocity gauge** (preferred, origin-independent): the hypervirial
      relation ⟨0|∇|n⟩ = ω_n ⟨0|r|n⟩ (exact for exact states) replaces d by
      ⟨0|∇|n⟩/ω_n, so  R_n^vel = ⟨0|∇|n⟩·g / (2 ω_n).  Shifting the gauge
      origin by **a** adds ⟨0|∇|n⟩·(**a**×⟨0|∇|n⟩)/(2ω) = 0, so this form does
      not depend on where the molecule sits — even in a finite basis.
    * **length gauge**: R_n^len = ½ d·g — depends on the gauge origin in a
      finite basis (PySCF uses the nuclear charge centre); converges to the
      velocity value as the basis approaches completeness.

    PySCF conventions (verified against the libcint integral definitions):
    ``td.transition_dipole()`` = d, ``td.transition_velocity_dipole()`` =
    +⟨0|∇|n⟩ (from ``int1e_ipovlp`` = ⟨∇μ|ν⟩, negated), and
    ``td.transition_magnetic_dipole()`` = −g (``int1e_cg_irxp`` = ⟨μ|r×∇|ν⟩,
    negated). Hence R^vel = −V·M / (2ω) and R^len = −½ D·M. The arbitrary
    sign of each eigenvector cancels in both products.

    Args:
        td: A solved PySCF TDHF/TDDFT/TDA object (``td.e``/``td.xy`` set).

    Returns:
        ``(velocity, length)`` — two lists, one value per state, in
        10⁻⁴⁰ esu²·cm².

    Raises:
        NotImplementedError: For ECP / pseudopotential molecules (PySCF does
            not implement the non-local commutator terms needed for the
            velocity and magnetic dipole operators there).
    """
    import numpy as _np

    omega = _np.asarray(td.e, dtype=float)  # Hartree
    d = _np.asarray(td.transition_dipole(), dtype=float)
    v = _np.asarray(td.transition_velocity_dipole(), dtype=float)
    m = _np.asarray(td.transition_magnetic_dipole(), dtype=float)
    with _np.errstate(divide="ignore", invalid="ignore"):
        r_vel = _np.where(omega > 0, -_np.einsum("sx,sx->s", v, m) / (2.0 * omega), 0.0)
    r_len = -0.5 * _np.einsum("sx,sx->s", d, m)
    k = ROTATORY_AU_TO_1E40_CGS
    return [float(x) * k for x in r_vel], [float(x) * k for x in r_len]


# ============================================================================
# Result dataclass
# ============================================================================


# The iterative (Davidson) excited-state solver converges to the roots its
# start vectors overlap with, so asking it for exactly n states can return n
# roots that are not the lowest n: UHF OH/6-31G with 2 states misses its
# 4.5 eV state, and NH2 its 7.5 eV state with 2 or 3. Solving for a few
# extra states and keeping the lowest n fixed every case checked (UHF, UKS,
# RKS; 2, 5 and 10 states needed at most +3).
def solver_nstates(nstates: int, mo_occ: Any) -> int:
    """States to ask the solver for so the lowest *nstates* are found.

    ``nstates + max(3, ceil(0.3 * nstates))``, capped at the number of
    single excitations (occupied x virtual, per spin channel).
    """
    import math

    import numpy as np

    occ = np.asarray(mo_occ)
    dim: int
    if occ.ndim == 1:
        n_occ = int((occ > 0).sum())
        dim = n_occ * (int(occ.size) - n_occ)
    else:
        dim = int(sum(int((o > 0).sum()) * int((o == 0).sum()) for o in occ))
    want = int(nstates) + max(3, math.ceil(0.3 * int(nstates)))
    return max(int(nstates), min(want, dim)) if dim > 0 else int(nstates)


def _keep_lowest(td: Any, nstates: int) -> None:
    """Trim a solved TD object to its lowest *nstates* roots, in place."""
    import numpy as np

    e = np.asarray(td.e)
    order = np.argsort(e)[: int(nstates)]
    td.e = e[order]
    td.xy = [td.xy[i] for i in order]
    conv = getattr(td, "converged", None)
    if conv is not None and np.ndim(conv) > 0 and len(conv) == len(e):
        td.converged = np.asarray(conv)[order]


@dataclass
class TDDFTResult:
    """Structured output from a TD-DFT excited-state calculation.

    Attributes:
        energy_hartree: Ground-state SCF energy in Hartrees.
        homo_lumo_gap_ev: HOMO-LUMO gap in eV from the ground-state SCF,
            or ``None``.
        converged: ``True`` when the ground-state SCF converged, the TD
            solve ran and produced states, and — whenever per-root status is
            available — at least one requested root actually converged
            (relaxed from "every root" to "at
            least one root", since it is routine for a Davidson solve's
            higher/harder roots to miss the default iteration budget while
            the lower, physically relevant ones are fine). ``False`` only
            for a solve that raised, returned no states, or (when
            ``td_converged`` is known) converged *none* of them — an
            SCF-only flag is not overall success for a calculation whose
            deliverable is the excited states. A PySCF build that doesn't
            expose ``td.converged`` at all (``td_converged is None``) is
            treated as "no per-root information available", not as
            "unconverged" — it does not by itself flip this to ``False``.
            See ``td_converged``/``n_converged_states`` for the per-root
            detail this folds together.
        n_iterations: Number of ground-state SCF macro-iterations.
        method: DFT functional or HF method used.
        basis: Basis set.
        formula: Hill-notation molecular formula.
        excitation_energies_ev: Vertical excitation energies in eV.
        oscillator_strengths: Oscillator strengths (dimensionless).
            Bright (optically allowed) transitions have f > ~0.01.
        nstates: Number of excited states requested.
    """

    energy_hartree: float
    homo_lumo_gap_ev: Optional[float]
    converged: bool
    n_iterations: int
    method: str
    basis: str
    formula: str
    excitation_energies_ev: List[float] = field(default_factory=list)
    oscillator_strengths: List[float] = field(default_factory=list)
    nstates: int = 10
    density_fit: bool = False
    # Per-root Davidson convergence from the TD solver itself,
    # distinct from the ground-state SCF's own converged flag above. None
    # if the TD solve never ran (e.g. it raised before td.kernel()
    # completed) or the installed PySCF doesn't expose td.converged.
    td_converged: Optional[List[bool]] = None
    # Count of roots whose td_converged flag is True — distinguishes
    # "requested" (nstates), "returned" (len(excitation_energies_ev)), and
    # "converged" root counts, since a Davidson solve can return energies
    # for roots it never actually converged.
    n_converged_states: Optional[int] = None
    # The actual PySCF class dispatched for the
    # ground-state SCF (e.g. "RHF", "UHF", "RKS", "UKS"); "" for an older
    # saved result.
    scf_variant: str = ""
    # PCM solvent (None = gas phase). Ground state: equilibrium PCM with the
    # static dielectric. Excitations: non-equilibrium (optical dielectric).
    solvent: Optional[str] = None
    # Ground-state analysis of the reference SCF, so TD-DFT
    # results fill the Energies, Isosurface and Populations panels too.
    mo_energy_hartree: Optional[Any] = None
    mo_occ: Optional[Any] = None
    mo_coeff: Optional[Any] = None
    pyscf_mol_atom: Optional[List] = None
    pyscf_mol_basis: Optional[str] = None
    atom_symbols: Optional[List[str]] = None
    mulliken_charges: Optional[List[float]] = None
    npa_charges: Optional[List[float]] = None
    bond_orders: Optional[List[Dict[str, Any]]] = None
    dipole_moment_debye: Optional[float] = None
    dipole_vector_debye: Optional[List[float]] = None
    spin_square: Optional[float] = None
    # ECD (electronic circular dichroism): rotatory strengths, one per
    # excited state, in 10⁻⁴⁰ esu²·cm² (see :func:`rotatory_strengths`).
    # Velocity gauge is the origin-independent one the ECD panel plots;
    # length gauge is kept for comparison. Empty when not computed (TD solve
    # failed, ECP basis, or an older saved result).
    rotatory_strengths_velocity: List[float] = field(default_factory=list)
    rotatory_strengths_length: List[float] = field(default_factory=list)

    @property
    def energy_ev(self) -> float:
        """Ground-state SCF energy in electronvolts."""
        return self.energy_hartree * HARTREE_TO_EV

    def wavelengths_nm(self) -> List[float]:
        """Return excitation wavelengths in nm (λ = 1239.84 / E_eV)."""
        return [
            _EV_TO_NM / e if e > 0 else float("inf")
            for e in self.excitation_energies_ev
        ]


def _use_optical_dielectric(td: Any, solvent: Optional[str], stream: Any) -> None:
    """Point a PCM TD object's (non-equilibrium) solvent at *solvent*'s eps_inf.

    PySCF's PCM TD-DFT defaults to non-equilibrium solvation with a fixed
    optical dielectric of 1.78 (water). Other solvents get their own n^2.
    """
    from . import config as _config

    eps_inf = _config.SOLVENT_OPTICAL_EPS.get(solvent or "")
    with_solvent = getattr(td, "with_solvent", None)
    if eps_inf is None or with_solvent is None:
        return
    if getattr(with_solvent, "equilibrium_solvation", False):
        return
    try:
        with_solvent.reset()
        with_solvent.eps = eps_inf
        with_solvent.build()
    except Exception as exc:  # noqa: BLE001 — keep PySCF's default eps_inf
        logger.warning("Could not set optical dielectric for %s: %s", solvent, exc)
        return
    try:
        stream.write(
            f"\nPCM ({solvent}): ground state with eps = "
            f"{_config.SOLVENT_OPTIONS.get(solvent or '', float('nan')):.2f}; "
            f"excitations non-equilibrium with eps_inf = {eps_inf:.3f}.\n"
        )
    except Exception:  # noqa: BLE001 — cleanup (stream may be closed)
        pass


# ============================================================================
# Main function
# ============================================================================


def run_tddft_calc(
    molecule: Molecule,
    method: str = "B3LYP",
    basis: str = "STO-3G",
    nstates: int = 10,
    progress_stream: Optional[IO[str]] = None,
    scf_rescue: bool = True,
    solvent: Optional[str] = None,
) -> TDDFTResult:
    """Run a TD-DFT excited-state calculation to obtain UV-Vis absorption data.

    Converges the ground-state SCF, then runs the time-dependent response
    equations to compute the requested number of vertical excitation energies
    and their oscillator strengths.

    When *method* is ``'RHF'`` or ``'UHF'``, the function uses full TDHF
    (RPA — NOT the CIS/Tamm-Dancoff approximation; see the module
    docstring) rather than TD-DFT, and writes a note to *progress_stream*.
    For a proper
    UV-Vis simulation, a DFT functional such as ``'B3LYP'`` or ``'PBE0'`` is
    strongly recommended.

    Args:
        molecule: Validated :class:`~quantui.molecule.Molecule`.
        method: DFT functional (e.g. ``'B3LYP'``, ``'PBE0'``,
            ``'CAM-B3LYP'``) or ``'RHF'``/``'UHF'`` for TDHF.
            Default: ``'B3LYP'``.
        basis: Basis set name.  Default: ``'STO-3G'``.
        nstates: Number of excited states to compute.  Default: 10.
        progress_stream: Optional writable text stream for live PySCF output.
        scf_rescue: Whether the ground-state SCF automatically retries
            through the shared rescue helper on non-convergence
            (see :mod:`quantui.scf_robust`). Default ``True``.
        solvent: PCM solvent name (``config.SOLVENT_OPTIONS``) or ``None``.
            The ground state is solvated with the static dielectric constant;
            the vertical excitations use non-equilibrium solvation with the
            solvent's optical dielectric constant
            (``config.SOLVENT_OPTICAL_EPS``), because only the solvent's
            electrons can follow a fast electronic transition.

    Returns:
        :class:`TDDFTResult` with excitation energies and oscillator strengths.

    Raises:
        ImportError: If PySCF is not installed.
        RuntimeError: If the ground-state SCF calculation fails.  If the
            TD calculation fails, excitation lists are empty and a warning
            is written to progress_stream — no exception is raised.
    """
    # Post-HF methods (MP2/CCSD/CCSD(T)) have no special-casing below —
    # without this guard, method='CCSD' silently falls into the DFT
    # branch (sets mf.xc = "CCSD") and fails deep inside PySCF with a
    # cryptic "LibXCFunctional: name 'CCSD' not found" instead of a clear
    # message. TD-DFT/TDHF is not defined for these methods here.
    from . import config as _config

    if method.strip().upper() in _config.POST_HF_METHODS:
        raise ValueError(
            f"'{method}' is a post-HF method and cannot be used for "
            "TD-DFT/UV-Vis — use RHF/UHF (TDHF) or a DFT functional "
            "instead."
        )

    try:
        from pyscf import dft, gto, scf
    except ImportError as exc:
        raise ImportError(
            "PySCF is not installed — cannot run TD-DFT.\n"
            "PySCF requires Linux, macOS, or WSL."
        ) from exc

    stream: IO[str] = progress_stream if progress_stream is not None else sys.stdout

    # See quantui/c_stderr.py — captures fd-2 stderr
    # from libcint / BLAS / LAPACK / TDA solver C code and relays to
    # ``stream`` on exit. POSIX-only; no-op on Windows.
    from quantui.c_stderr import capture_c_stderr

    with capture_c_stderr(stream):
        return _run_tddft_calc_body(
            molecule=molecule,
            method=method,
            basis=basis,
            nstates=nstates,
            progress_stream=progress_stream,
            scf_rescue=scf_rescue,
            solvent=solvent,
            _dft=dft,
            _gto=gto,
            _scf=scf,
            stream=stream,
        )


def _run_tddft_calc_body(
    *,
    molecule: Molecule,
    method: str,
    basis: str,
    nstates: int,
    progress_stream: Optional[IO[str]],
    scf_rescue: bool = True,
    solvent: Optional[str] = None,
    _dft: Any,
    _gto: Any,
    _scf: Any,
    stream: IO[str],
) -> TDDFTResult:
    """Inner body of :func:`run_tddft_calc` (split out for stderr-capture wrap)."""
    dft, gto, scf = _dft, _gto, _scf

    # ── Build Mole object ────────────────────────────────────────────────────
    from .inorganic_guards import ecp_for_basis

    mol = gto.Mole()
    mol.atom = molecule.to_pyscf_format()
    mol.basis = basis
    # Heavy-element ECP (LANL2DZ / def2); empty dict for all-electron bases.
    mol.ecp = ecp_for_basis(basis, molecule.atoms)
    mol.charge = molecule.charge
    mol.spin = molecule.multiplicity - 1
    mol.verbose = 4
    mol.stdout = stream
    from .session_calc import build_mole

    build_mole(mol)

    # ── SCF ──────────────────────────────────────────────────────────────────
    # Open-shell + RHF would run ROHF, which has no TDHF (audit GEOM-10).
    from .reorganization_energy import promote_open_shell_hf

    method = promote_open_shell_hf(method, molecule.multiplicity, stream)
    method_upper = method.upper()
    using_hf = method_upper in ("RHF", "UHF")

    if method_upper == "RHF":
        mf = scf.RHF(mol)
        scf_variant = type(mf).__name__
    elif method_upper == "UHF":
        mf = scf.UHF(mol)
        scf_variant = type(mf).__name__
    else:
        # Route through resolve_xc + maybe_apply_d3 so
        # methods like wB97X-D3(BJ) (an xc alias plus D3) map cleanly.
        from .session_calc import maybe_apply_d3, resolve_xc

        mf = dft.RKS(mol) if mol.spin == 0 else dft.UKS(mol)
        # Capture before maybe_apply_d3 can wrap/rename it.
        scf_variant = type(mf).__name__
        mf.xc = resolve_xc(method)
        mf, _ = maybe_apply_d3(mf, method, progress_stream=progress_stream)

    # Density fitting (RI), opt-in. Off by default. TD-DFT is where the
    # measured win is largest (~1.6x on aspirin), so this is the primary target.
    from .density_fitting import try_density_fit as _try_density_fit

    mf, density_fit_used = _try_density_fit(mf)

    # Implicit solvent (PCM) for the ground state; the TD step below switches
    # the solvent to its non-equilibrium (optical) response.
    from .session_calc import apply_pcm

    mf, pcm_solvent = apply_pcm(mf, solvent, progress_stream=progress_stream)

    if using_hf and progress_stream is not None:
        try:
            progress_stream.write(
                "\nNote: Using TDHF/RPA for excited states — RHF/UHF was selected.\n"
                "This is full TDHF (the random-phase approximation, with\n"
                "excitation/de-excitation coupling), not the CIS/Tamm-Dancoff\n"
                "approximation. For a proper TD-DFT UV-Vis spectrum, use a DFT\n"
                "functional such as B3LYP or PBE0 in the Method dropdown.\n\n"
            )
        except Exception:  # noqa: BLE001 — cleanup (stream may be closed)
            pass

    # Cooperative cancel between SCF cycles.
    from .cancellation import attach_scf_cancel_callback, cancel_check_from_stream
    from .log_utils import emit_status

    attach_scf_cancel_callback(mf, cancel_check_from_stream(stream))

    emit_status(stream, "Running SCF (ground state)…")
    from .scf_robust import run_scf_with_rescue

    try:
        energy_hartree = float(
            run_scf_with_rescue(mf, rescue=scf_rescue, stream=stream)
        )
    except Exception as exc:
        raise RuntimeError(
            f"SCF failed for {molecule.get_formula()} ({method}/{basis}): {exc}"
        ) from exc

    converged = bool(getattr(mf, "converged", False))
    n_iterations = int(getattr(mf, "cycles", -1))

    # ── HOMO-LUMO gap (non-fatal) ────────────────────────────────────────────
    homo_lumo_gap_ev: Optional[float] = None
    try:
        import numpy as _np

        mo_occ = mf.mo_occ
        mo_energy = mf.mo_energy
        if isinstance(mo_energy, (list, _np.ndarray)) and hasattr(
            mo_energy[0], "__len__"
        ):
            mo_e_ref, mo_occ_ref = mo_energy[0], mo_occ[0]
        else:
            mo_e_ref, mo_occ_ref = mo_energy, mo_occ
        n_occ = int((_np.array(mo_occ_ref) > 0).sum())
        if 0 < n_occ < len(mo_e_ref):
            homo_lumo_gap_ev = float(
                (mo_e_ref[n_occ] - mo_e_ref[n_occ - 1]) * HARTREE_TO_EV
            )
    except Exception as exc:
        logger.debug("HOMO-LUMO gap extraction failed in TD-DFT calc: %s", exc)

    # ── Ground-state analysis ───────────────────────────────────────────────
    from .session_calc import ground_state_analysis

    _gs = ground_state_analysis(mf, molecule, basis, label=f"{method}/{basis} TD")

    # ── TD-DFT / TDHF ────────────────────────────────────────────────────────
    excitation_energies_ev: List[float] = []
    oscillator_strengths: List[float] = []
    # td.kernel() copies energies/oscillator strengths without
    # checking td.converged (a per-root array from the Davidson solve). A
    # real one-iteration-limited TDHF/6-31G water solve had
    # converged=[False, False, False] yet reported success with three
    # excitations. scf_converged is this function's SCF-only flag (the old
    # sole source of `converged` below); td_converged/n_converged_states
    # carry the TD solve's own per-root status.
    scf_converged = converged
    td_converged: Optional[List[bool]] = None
    n_converged_states: Optional[int] = None
    rotatory_strengths_velocity: List[float] = []
    rotatory_strengths_length: List[float] = []

    try:
        emit_status(
            stream,
            f"Solving {'TDHF/RPA' if using_hf else 'TD-DFT'} "
            f"excited states ({nstates})…",
        )
        td = mf.TDHF() if using_hf else mf.TDDFT()
        if pcm_solvent:
            _use_optical_dielectric(td, pcm_solvent, stream)
        td.nstates = solver_nstates(nstates, mf.mo_occ)
        # verbose=5 (DEBUG) is what surfaces PySCF's per-root "root %d
        # converged" lines during the Davidson solve — the only progress
        # signal available while it runs. _LogCapture.write in app.py greps
        # for per-root convergence lines to update the live status label.
        td.verbose = 5
        td.stdout = stream
        td.kernel()
        if td.nstates > nstates:
            _keep_lowest(td, nstates)
            try:
                stream.write(
                    f"\nSolved for {td.nstates} states and kept the lowest "
                    f"{nstates} (the solver can skip low roots when asked for "
                    "exactly the number wanted).\n"
                )
            except Exception:  # noqa: BLE001 — cleanup (stream may be closed)
                pass

        excitation_energies_ev = [float(e) * HARTREE_TO_EV for e in td.e]
        osc = td.oscillator_strength()
        oscillator_strengths = [float(f) for f in osc]

        _raw_td_converged = getattr(td, "converged", None)
        if _raw_td_converged is not None:
            td_converged = [bool(c) for c in _raw_td_converged]
            n_converged_states = sum(td_converged)

        # ECD rotatory strengths — cheap one-electron contractions, but
        # never allowed to fail the TD-DFT run (ECP bases raise
        # NotImplementedError in PySCF; anything else is logged and skipped).
        try:
            r_vel, r_len = rotatory_strengths(td)
            if len(r_vel) == len(excitation_energies_ev):
                rotatory_strengths_velocity, rotatory_strengths_length = r_vel, r_len
        except Exception as exc:  # noqa: BLE001 — optional extra
            logger.info("Rotatory strengths (ECD) skipped: %s", exc)
            try:
                stream.write(f"\nNote: ECD rotatory strengths not computed ({exc}).\n")
            except Exception:  # noqa: BLE001 — cleanup (stream may be closed)
                pass

    except Exception as exc:
        logger.warning("TD-DFT/TDHF calculation failed: %s", exc)
        if progress_stream is not None:
            try:
                progress_stream.write(f"\n⚠ TD-DFT failed: {exc}\n")
            except Exception:  # noqa: BLE001 — cleanup (stream may be closed)
                pass

    # Overall success requires the TD solve to have actually
    # produced converged roots, not just a ground-state SCF. A TD-DFT run
    # whose entire purpose is the excited states is not "converged" if the
    # Davidson solve raised before producing any roots, or if none of the
    # roots it returned ever converged.
    #
    # Code review (2026-09): requiring *every* requested root to converge
    # was too strict — a Davidson solve for nstates > a few routinely leaves
    # the higher/harder roots short of the default iteration budget while
    # the lower ones (usually what a UV-Vis analysis actually cares about)
    # are fine, so a perfectly normal multi-state run was always flagged
    # "treat with caution". Relaxed to "at least one requested root
    # converged" — still catches the original failure (a
    # solve where every root came back unconverged), and n_converged_states
    # below still reports the exact per-root tally for anyone who wants it.
    #
    # Separately, when the installed PySCF doesn't expose ``td.converged``
    # at all, td_converged stays None — that is "no information", not
    # "unconverged", and must not by itself force converged=False (it used
    # to, forcing every TD-DFT/TDHF result on such a build to be flagged).
    converged = (
        scf_converged
        and excitation_energies_ev != []
        and (td_converged is None or any(td_converged))
    )

    return TDDFTResult(
        energy_hartree=energy_hartree,
        homo_lumo_gap_ev=homo_lumo_gap_ev,
        converged=converged,
        n_iterations=n_iterations,
        method=method,
        basis=basis,
        formula=molecule.get_formula(),
        excitation_energies_ev=excitation_energies_ev,
        oscillator_strengths=oscillator_strengths,
        nstates=nstates,
        density_fit=density_fit_used,
        scf_variant=scf_variant,
        solvent=pcm_solvent,
        td_converged=td_converged,
        n_converged_states=n_converged_states,
        mo_energy_hartree=_gs["mo_energy_hartree"],
        mo_occ=_gs["mo_occ"],
        mo_coeff=_gs["mo_coeff"],
        pyscf_mol_atom=_gs["pyscf_mol_atom"],
        pyscf_mol_basis=_gs["pyscf_mol_basis"],
        atom_symbols=_gs["atom_symbols"],
        mulliken_charges=_gs["mulliken_charges"],
        npa_charges=_gs["npa_charges"],
        bond_orders=_gs["bond_orders"],
        dipole_moment_debye=_gs["dipole_moment_debye"],
        dipole_vector_debye=_gs["dipole_vector_debye"],
        spin_square=_gs["spin_square"],
        rotatory_strengths_velocity=rotatory_strengths_velocity,
        rotatory_strengths_length=rotatory_strengths_length,
    )
