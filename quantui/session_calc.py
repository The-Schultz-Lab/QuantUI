"""
In-session quantum chemistry calculation using PySCF directly.

Runs SCF calculations in the current Jupyter kernel and returns structured
data. PySCF's verbose output is routed through mol.stdout so the notebook
can display live SCF iterations in a widget.

Platform notes
--------------
PySCF is **Linux / macOS / WSL only** — not available on native Windows.
This module imports PySCF lazily inside :func:`run_in_session` so it can
be imported safely on any platform without raising at import time.

Typical notebook usage
----------------------
>>> from quantui import run_in_session, SessionResult
>>> result = run_in_session(molecule, method="RHF", basis="6-31G")
>>> print(result.summary())
"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from typing import IO, Any, Dict, List, Optional, Tuple

from .molecule import Molecule

logger = logging.getLogger(__name__)

# CODATA 2018. PySCF's ``pyscf.data.nist.HARTREE2EV`` is the CODATA 2014
# value 27.21138602; the difference (~6e-8 eV/Ha) is negligible here.
HARTREE_TO_EV: float = 27.211386245988


def frontier_orbital_energies(mo_energy: Any, mo_occ: Any) -> Optional[tuple]:
    """Return ``(homo, lumo)`` (input units) over every spin channel, or None.

    Restricted input is 1-D. Unrestricted input (UHF/UKS) is ``(2, n_mo)``;
    the frontier orbitals are then ``max(HOMO_a, HOMO_b)`` and
    ``min(LUMO_a, LUMO_b)`` -- using the alpha channel alone overstates the
    gap of a radical (OH, UHF/STO-3G: 28.6 eV alpha-only vs 20.1 eV), audit
    VIZ-4. A channel's HOMO/LUMO follow the aufbau count of occupied
    orbitals (energies are sorted per channel), matching the orbital diagram.

    One-electron systems (H atom, H2+): PySCF sets the two-electron potential
    to zero when ``mol.nelectron <= 1``, so the empty beta orbitals merely
    duplicate the alpha ones and would give a spurious zero gap. Only the
    occupied channel is used then (the alpha gap).
    """
    import numpy as _np

    e = _np.asarray(mo_energy, dtype=float)
    o = _np.asarray(mo_occ, dtype=float)
    if e.ndim == 1:
        channels = [(e, o)]
    else:
        channels = [(e[k], o[k]) for k in range(e.shape[0])]
        if float(o.sum()) <= 1.0 + 1e-8:
            channels = [(ec, oc) for ec, oc in channels if (oc > 0).any()]
    homos: list = []
    lumos: list = []
    for ec, oc in channels:
        n = int((oc > 0).sum())
        if n > 0:
            homos.append(float(ec[n - 1]))
        if n < len(ec):
            lumos.append(float(ec[n]))
    if not homos or not lumos:
        return None
    return max(homos), min(lumos)


def homo_lumo_gap_hartree(mo_energy: Any, mo_occ: Any) -> Optional[float]:
    """Frontier HOMO-LUMO gap in the input units (spin-aware, see above)."""
    fr = frontier_orbital_energies(mo_energy, mo_occ)
    return None if fr is None else fr[1] - fr[0]


# ============================================================================
# Result dataclass
# ============================================================================


@dataclass
class SessionResult:
    """
    Structured output from a completed in-session quantum chemistry calculation.

    Attributes:
        energy_hartree: Total SCF energy in Hartrees.
        homo_lumo_gap_ev: HOMO-LUMO gap in electronvolts, or ``None`` if the
            gap cannot be determined (e.g. open-shell UHF with complex orbital
            occupations, or too few occupied orbitals).
            For a 2-D ``mo_energy`` (UHF/UKS) it is the frontier gap across
            both spin channels (see :func:`frontier_orbital_energies`), and
            the result card labels it "HOMO-LUMO gap (both spin channels)".
        converged: ``True`` if the SCF iterations reached the convergence
            threshold; ``False`` if the maximum iteration count was hit.
        n_iterations: Number of SCF macro-iterations completed.  May be
            ``-1`` if the underlying calculator does not expose this.
        method: Calculation method used (e.g. ``'RHF'``, ``'UHF'``).
        basis: Basis set used (e.g. ``'6-31G'``, ``'STO-3G'``).
        formula: Hill-notation molecular formula of the input molecule.
        scf_rescue_stage: Which SCF-rescue stage (if any) produced this
            result — ``"none"`` (converged on the first try, or rescue was
            disabled), ``"bootstrap"``, ``"level_shift"``, or ``"failed"``
            (both stages tried, still not converged). See
            :mod:`quantui.scf_robust`.
        spin_square: ⟨S²⟩ of the SCF (reference) wavefunction for an
            open-shell or unrestricted calculation, ``None`` for closed
            shell. The exact value is S(S+1) (0.75 for a doublet); an
            unrestricted SCF can exceed it (spin contamination).
        scf_variant: The actual PySCF class dispatched (``"RHF"``,
            ``"UHF"``, ``"ROHF"``, ``"RKS"``, ``"UKS"``) — the
            restricted/unrestricted choice is automatic from multiplicity,
            not a user toggle, so this is how a results panel or a saved
            result confirms which one actually ran.
    """

    energy_hartree: float
    homo_lumo_gap_ev: Optional[float]
    converged: bool
    n_iterations: int
    method: str
    basis: str
    formula: str
    atom_symbols: Optional[List[str]] = None
    mulliken_charges: Optional[List[float]] = None
    # Natural (NPA) charges from PySCF's natural atomic orbitals
    # (quantui.population_analysis). ``None`` when not computed (non-PySCF
    # engine, failure, or a result saved before NPA existed).
    npa_charges: Optional[List[float]] = None
    # Mayer / Wiberg (NAO-basis) bond orders, CHEM.3: list of
    # {"i", "j", "mayer", "wiberg"} for atom pairs (0-based) above
    # population_analysis.BOND_ORDER_MIN. ``None`` when not computed.
    bond_orders: Optional[List[Dict[str, Any]]] = None
    dipole_moment_debye: Optional[float] = None
    # Cartesian dipole components in Debye (same frame as molecular coords).
    # Magnitude is ``dipole_moment_debye``; kept separately so older results
    # without a vector still show ‖μ‖ on the card.
    dipole_vector_debye: Optional[List[float]] = None
    mp2_correlation_hartree: Optional[float] = None
    # CCSD post-HF correlation energy (Hartree), populated when method is
    # ``"CCSD"`` or ``"CCSD(T)"``. ``None`` for HF/DFT/MP2 paths. The
    # ``energy_hartree`` field already includes this correlation when set
    # (matches the existing ``mp2_correlation_hartree`` convention).
    ccsd_correlation_hartree: Optional[float] = None
    # CCSD(T) perturbative-triples correction (Hartree), populated only when
    # method is ``"CCSD(T)"``. ``None`` for plain CCSD. Again, included in
    # ``energy_hartree`` when set.
    ccsd_t_correction_hartree: Optional[float] = None
    # Whether the CCSD amplitude iterations themselves converged (AUDIT
    # F07). ``None`` unless method is ``"CCSD"``/``"CCSD(T)"``. ``converged``
    # above already folds this in (False whenever this is False), but a
    # caller inspecting *why* wants this separated from the HF reference's
    # own convergence.
    cc_converged: Optional[bool] = None
    # GPU offload status. ``gpu_used`` is True only when the
    # SCF object was successfully migrated to gpu4pyscf for this run.
    # ``gpu_name`` carries the CUDA device name when ``gpu_used`` is True so
    # the result card can show *which* GPU ran the calc.
    gpu_used: bool = False
    gpu_name: Optional[str] = None
    # Whether density fitting (RI) was applied to the SCF for this run.
    # ``False`` for exact four-centre integrals (the default) and for the
    # post-HF paths, which are never fitted here.
    density_fit: bool = False
    # Whether Grimme D3 dispersion was actually applied. ``None``
    # when the method doesn't use D3 (e.g. RHF, or a functional whose
    # dispersion is built in, like wB97X-D); ``True``/``False`` when it does
    # and ``pyscf.dftd3`` was/wasn't importable. A ``False`` result is
    # missing its dispersion correction even though ``method`` still reads
    # e.g. "PBE-D3" — see :func:`maybe_apply_d3` and :meth:`summary`.
    dispersion_applied: Optional[bool] = None
    solvent: Optional[str] = None
    # <S^2> of the SCF reference for an open-shell (or any
    # unrestricted) calculation; None for closed-shell RHF/RKS. Compare with
    # the ideal S(S+1) to judge spin contamination.
    spin_square: Optional[float] = None
    # Spin multiplicity the calculation ran with (2S+1), so the ideal ⟨S²⟩
    # is known wherever the result goes. None on engines that do not set it.
    multiplicity: Optional[int] = None
    mo_energy_hartree: Optional[Any] = None  # np.ndarray (n_mo,) or (2, n_mo) UHF
    mo_occ: Optional[Any] = None  # np.ndarray (n_mo,) or (2, n_mo) UHF
    mo_coeff: Optional[Any] = None  # np.ndarray (n_ao, n_mo) or (2, n_ao, n_mo) UHF
    pyscf_mol_atom: Optional[Any] = None  # list of (symbol, [x,y,z]) tuples (Angstrom)
    pyscf_mol_basis: Optional[str] = None  # basis set string for cube generation
    # SCF-rescue provenance — one of
    # quantui.scf_robust.SCF_RESCUE_{NONE,BOOTSTRAP,LEVEL_SHIFT,FAILED}. A
    # result that silently benefited from a rescue should say so, not read
    # like an ordinary convergence.
    scf_rescue_stage: str = "none"
    # The actual PySCF class dispatched (e.g. "RHF", "UHF",
    # "ROHF", "RKS", "UKS"), captured before any density-fit/PCM/GPU wrap.
    # "" for an older saved result that predates this field.
    scf_variant: str = ""
    # Quantum-engine provenance. Older saved results default to PySCF because
    # it was QuantUI's sole engine before the PyFock engine was added.
    engine_id: str = "pyscf"
    # SCF stability analysis (quantui.scf_stability.StabilityResult.to_dict()),
    # None when it was not requested.
    scf_stability: Optional[Dict[str, Any]] = None
    # Broken-symmetry start: {"flip_atoms": [0-based], "high_spin_multiplicity",
    # "high_spin_energy_hartree"}; None when not used.
    broken_symmetry: Optional[Dict[str, Any]] = None

    @property
    def energy_ev(self) -> float:
        """Total energy converted to electronvolts."""
        return self.energy_hartree * HARTREE_TO_EV

    def summary(self) -> str:
        """Return a multi-line human-readable result summary suitable for printing."""
        lines = [
            "=" * 60,
            "Calculation Results",
            "=" * 60,
            f"  Molecule      : {self.formula}",
            f"  Engine        : {self.engine_id}",
            f"  Method/Basis  : {self.method}/{self.basis}",
            f"  SCF converged : {'Yes' if self.converged else 'NO — treat results with caution'}",
            f"  Iterations    : {self.n_iterations}",
            f"  Total energy  : {self.energy_hartree:.8f} Ha",
        ]
        if self.homo_lumo_gap_ev is not None:
            lines.append(f"  HOMO-LUMO gap : {self.homo_lumo_gap_ev:.4f} eV")
        if self.dispersion_applied is False:
            lines.append(
                f"  Warning: {self.method} requires D3 dispersion, but no D3 backend "
                "(pyscf-dispersion) was installed — this result has NO "
                "dispersion correction."
            )
        if self.cc_converged is False:
            lines.append(
                "  Warning: CCSD amplitude iterations did NOT converge — the "
                "correlation energy above is unreliable."
            )
        lines += [
            "=" * 60,
            (
                "Calculation completed successfully."
                if self.converged
                else "Warning: SCF did not converge — try a different starting geometry, basis, or method."
            ),
            "=" * 60,
        ]
        return "\n".join(lines)


# ============================================================================
# Main function
# ============================================================================


# Maps QuantUI display names → PySCF xc strings where they differ.
#
# ``wB97X-D`` is a special case, but NOT the one this table used to assume.
# PySCF rejects ``mf.xc = "wb97x-d"`` — but not because it needs
# an external dispersion correction composed on: PySCF's own xc_code parser
# (``pyscf.scf.dispersion.parse_dft``) black-lists the short "wb97x-d" /
# "wb97x_d" spellings specifically because they're ambiguous between the
# original Chai & Head-Gordon (2008) wB97X-D functional (its own built-in
# empirical dispersion, baked into the fit, no Grimme correction needed) and
# a Grimme-D3-corrected bare wB97X. Aliasing to bare ``wb97x`` and applying
# external Grimme D3 (as this table previously did) silently calculates a
# *different* functional: wb97x has omega=0.3 range separation, wb97x-d has
# omega=0.2 and different short-range exact exchange (confirmed via
# ``pyscf.dft.libxc.rsh_coeff``) — not just a different dispersion model.
#
# The actual wB97X-D functional is available directly under its full LibXC
# name, which PySCF's short-alias black-list does not intercept. LibXC holds
# only its exchange-correlation part: the Chai/Head-Gordon atom-pair
# dispersion term that completes wB97X-D is added by
# :mod:`quantui.chg_dispersion` (see :func:`maybe_apply_d3`), not by D3.
_XC_ALIAS: Dict[str, str] = {
    "M06-L": "m06l",
    "wB97X-D": "hyb_gga_xc_wb97x_d",  # true Chai/Head-Gordon 2008 functional
    "CAM-B3LYP": "camb3lyp",
    "PBE-D3": "pbe",  # base functional; D3 applied separately
}
# Methods that require Grimme D3 dispersion correction, mapped to PySCF's
# ``mf.disp`` version string. "-D3" means zero damping (Grimme 2010),
# not Becke-Johnson. wB97X-D is NOT here: its own
# dispersion term (CHG-damped, Grimme-2006 C6) is added by
# quantui.chg_dispersion instead — D3 on top would double-count it.
_D3_VERSION: Dict[str, str] = {"PBE-D3": "d3zero"}
_NEEDS_D3: frozenset = frozenset(_D3_VERSION)


def resolve_xc(method: str) -> str:
    """Map a QuantUI display method name to a PySCF xc string.

    Uses ``_XC_ALIAS`` case-insensitively so callers can pass either
    the display form (``"wB97X-D"``) or the upper form. Methods not
    in the alias table pass through unchanged.

    This is the single source of truth for QuantUI → PySCF xc-name
    translation. Every DFT entry point — ``session_calc``, ``freq_calc``,
    ``tddft_calc``, ``optimizer``, ``freq_ir_workers``, ``nmr_calc``,
    and the script-export path in ``config.py`` — should use this
    helper rather than passing ``method`` to PySCF directly. (Previously
    they didn't, which is why wB97X-D errored in tier 3
    SP calcs but ALSO would have errored in freq / opt / tddft.)
    """
    method_upper = method.upper()
    _key = next((k for k in _XC_ALIAS if k.upper() == method_upper), method)
    return _XC_ALIAS.get(_key, method)


def needs_d3(method: str) -> bool:
    """Return True when ``method`` requires external D3 dispersion.

    The DFT entry points should call this AFTER setting ``mf.xc`` to
    decide whether to wrap the SCF object in ``pyscf.dftd3.dftd3(mf)``.
    """
    method_upper = method.upper()
    _key = next((k for k in _XC_ALIAS if k.upper() == method_upper), method)
    return _key in _NEEDS_D3


def _d3_version(method: str) -> str:
    method_upper = method.upper()
    _key = next((k for k in _D3_VERSION if k.upper() == method_upper), method)
    return _D3_VERSION[_key]


def _d3_backend() -> Optional[str]:
    """Which D3 implementation is importable: ``"dispersion"``, ``"dftd3"`` or None."""
    try:
        import pyscf.dispersion  # noqa: F401
    except ImportError:
        pass
    else:
        return "dispersion"
    try:
        import pyscf.dftd3  # noqa: F401
    except ImportError:
        return None
    return "dftd3"


def maybe_apply_d3(mf, method: str, progress_stream=None):
    """Add Grimme D3 dispersion to ``mf`` if ``method`` requires it.

    Uses PySCF's built-in dispersion (``mf.disp``, backed by the
    ``pyscf-dispersion`` package), which also enters analytic gradients and
    Hessians, so optimizations and frequencies see it too. Falls back to
    the legacy ``pyscf.dftd3`` wrapper when only that extension is present.

    Returns ``(mf, dispersion_applied)``: the (possibly modified) mf object,
    and whether D3 was actually applied. ``dispersion_applied`` is ``True``
    when D3 was applied, ``False`` when the method needs D3 but no D3
    backend is installed (the result is missing its dispersion
    correction; callers should record this rather than keep reporting the
    original method label as if uncorrected = corrected), and ``None`` when
    the method doesn't use D3 at all.

    When no backend is available, always logs a warning (so every call site
    is visible in logs even without a progress stream), and additionally
    surfaces the warning via ``progress_stream`` when one is provided.
    """
    if str(method).upper() == "WB97X-D":
        # wB97X-D's own dispersion term (audit SCF-2): LibXC's wb97x_d holds
        # only the XC part. Needs nothing beyond numpy/PySCF, so it is
        # always applied; energy, gradients and Hessians all include it.
        from .chg_dispersion import CHG_DISP
        from .chg_dispersion import install as _install_chg

        _install_chg()
        mf.disp = CHG_DISP
        return mf, True
    if not needs_d3(method):
        return mf, None
    backend = _d3_backend()
    if backend == "dispersion":
        mf.disp = _d3_version(method)
        return mf, True
    if backend == "dftd3":
        from pyscf import dftd3 as _dftd3

        return _dftd3.dftd3(mf), True
    logger.warning(
        "No D3 backend (pyscf-dispersion) installed — running %s without "
        "D3 correction.",
        method,
    )
    if progress_stream is not None:
        try:
            progress_stream.write(
                f"\n⚠  No D3 backend (pyscf-dispersion) installed — running "
                f"{method} without D3 correction.\n"
            )
        except Exception:  # noqa: BLE001 — cleanup (stream may be closed)
            pass
    return mf, False


def resolve_solvent(solvent: Optional[str]) -> Optional[str]:
    """Canonical ``config.SOLVENT_OPTIONS`` name for *solvent* (case-insensitive).

    ``None``/empty means gas phase. An unknown name raises ``ValueError``
    rather than quietly running in the gas phase (a batch request may say
    ``"water"`` where the app says ``"Water"``).
    """
    if solvent is None or not str(solvent).strip():
        return None
    from . import config as _cfg

    wanted = str(solvent).strip().lower()
    for name in _cfg.SOLVENT_OPTIONS:
        if name.lower() == wanted:
            return name
    raise ValueError(
        f"Unknown solvent {solvent!r}. Available: "
        f"{', '.join(_cfg.SOLVENT_OPTIONS)}."
    )


def apply_pcm(mf, solvent: Optional[str], progress_stream=None):
    """Wrap ``mf`` in PySCF's PCM (C-PCM) for *solvent*, if one is given.

    The single PCM entry point for every calc type (single point,
    optimization steps, frequency reference + displacements, TD-DFT ground
    state), so they all use the same model and dielectric constants
    (``config.SOLVENT_OPTIONS``). Call it after density fitting and before
    GPU offload, as ``run_in_session`` does.

    Returns ``(mf, applied)``: ``applied`` is the canonical solvent name, or
    ``None`` when *solvent* is None or PySCF's solvent module fails (a
    warning then goes to *progress_stream* and the run continues in the gas
    phase). An unknown solvent name raises ``ValueError``.
    """
    name = resolve_solvent(solvent)
    if name is None:
        return mf, None
    from . import config as _cfg

    _eps = _cfg.SOLVENT_OPTIONS[name]
    try:
        from pyscf.solvent import PCM as _PCM

        mf = _PCM(mf)
        mf.with_solvent.eps = _eps
    except Exception as exc:  # noqa: BLE001 — optional probe (PySCF version drift)
        logger.debug("PCM solvent unavailable, falling back to gas phase: %s", exc)
        if progress_stream is not None:
            try:
                progress_stream.write(
                    "\n⚠  PCM solvent unavailable — running in gas phase.\n"
                )
            except Exception:  # noqa: BLE001 — cleanup (stream may be closed)
                pass
        return mf, None
    return mf, name


def build_mole(mol: Any) -> None:
    """``mol.build()`` without PySCF's copy of the running script.

    At ``verbose > NOTE`` PySCF's ``dump_input`` writes the whole
    ``__main__`` file into the output before its useful system info and
    ``[INPUT]`` summary. In the batch worker that file is ``worker.py``, so
    every SCF-based job's ``live.log`` got ~900 lines of QuantUI source.
    In Jupyter/Voilà ``__main__`` has no file and
    nothing changes. The attribute is hidden only for the build.
    """
    import __main__

    main_file: Optional[str] = getattr(__main__, "__file__", None)
    if main_file is None:
        mol.build()
        return
    try:
        del __main__.__file__
        mol.build()
    finally:
        __main__.__file__ = main_file


def _host_array(arr: Any) -> Any:
    """``arr`` as a NumPy array, copying from the GPU first for CuPy arrays.

    ``numpy.asarray(cupy_array)`` raises (NumPy refuses implicit device→host
    transfers), so CuPy's ``.get()`` is used when present. ``None`` passes
    through.
    """
    import numpy as _np

    if arr is None:
        return None
    get = getattr(arr, "get", None)
    if callable(get) and type(arr).__module__.startswith("cupy"):
        return _np.asarray(get())
    return _np.asarray(arr)


def ground_state_analysis(
    mf: Any,
    molecule: Molecule,
    basis: str,
    *,
    label: str = "",
    gpu_used: bool = False,
) -> Dict[str, Any]:
    """Mulliken/NPA charges, bond orders, dipole, ⟨S²⟩ and MO arrays of an SCF.

    Shared by Single Point, Frequency and TD-DFT so every
    result with a ground-state SCF can fill the Populations and Isosurface
    panels. Each piece is best-effort and ``None`` on failure.

    - For MP2/CCSD/CCSD(T), *mf* is the HF reference: charges and dipole are
      HF-reference values (the result card labels them so).
    - gpu4pyscf has no population analysis on the GPU object, so Mulliken
      falls back to ``mf.to_cpu()``; the same for ``spin_square``.
    - Mulliken and dipole are well defined for UHF/UKS.
    - NPA charges (natural atomic orbitals, :mod:`quantui.population_analysis`)
      use the total α+β density for an unrestricted/ROHF reference; Mayer
      and Wiberg bond orders use the α and β densities separately.
    - MO arrays are kept whole: ``(2, n)`` / ``(2, nao, nmo)`` for an
      unrestricted reference.
    - ⟨S²⟩ only for open-shell or unrestricted references.
    - ``pyscf_mol_atom`` is built from the molecule in Å; PySCF's own
      ``mol._atom`` is in Bohr.
    """
    import numpy as _np

    out: Dict[str, Any] = {
        "atom_symbols": list(molecule.atoms),
        "mulliken_charges": None,
        "npa_charges": None,
        "bond_orders": None,
        "dipole_moment_debye": None,
        "dipole_vector_debye": None,
        "spin_square": None,
        "mo_energy_hartree": None,
        "mo_occ": None,
        "mo_coeff": None,
        "pyscf_mol_atom": None,
        "pyscf_mol_basis": None,
    }

    def _cpu(name: str) -> Any:
        if not callable(getattr(mf, name, None)) and callable(
            getattr(mf, "to_cpu", None)
        ):
            return mf.to_cpu()
        return mf

    try:
        _, chg = _cpu("mulliken_pop").mulliken_pop(verbose=0)
        out["mulliken_charges"] = [float(c) for c in _host_array(chg)]
    except Exception as exc:
        logger.debug("Mulliken population extraction failed: %s", exc)
    try:
        from .population_analysis import scf_population_analysis

        out.update(scf_population_analysis(mf))
    except Exception as exc:
        logger.debug("NPA / bond-order analysis failed: %s", exc)
    try:
        dip = _host_array(mf.dip_moment(verbose=0))
        vec = [float(x) for x in dip.reshape(-1)[:3]]
        if len(vec) == 3:
            out["dipole_vector_debye"] = vec
            out["dipole_moment_debye"] = float(_np.linalg.norm(vec))
    except Exception as exc:
        logger.debug("Dipole moment extraction failed: %s", exc)

    try:
        out["mo_energy_hartree"] = _host_array(mf.mo_energy)
        out["mo_occ"] = _host_array(mf.mo_occ)
        out["mo_coeff"] = _host_array(mf.mo_coeff)
        out["pyscf_mol_atom"] = [
            (atom, list(map(float, coords)))
            for atom, coords in zip(molecule.atoms, molecule.coordinates)
        ]
        out["pyscf_mol_basis"] = basis
    except Exception as exc:
        # mo_coeff=None makes save_orbitals a no-op and empties the Energies
        # and Isosurface panels on History replay; make that visible.
        logger.warning(
            "MO array extraction failed for %s (%s): %s",
            molecule.get_formula(),
            label,
            exc,
        )
        try:
            from . import calc_log as _clog

            _clog.log_event(
                "mo_array_extract_failed",
                f"{label} on {molecule.get_formula()}",
                error=str(exc)[:300],
                gpu_used=gpu_used,
            )
        except Exception:  # noqa: BLE001 — telemetry self-guard
            pass

    unrestricted = out["mo_occ"] is not None and _np.ndim(out["mo_occ"]) == 2
    if molecule.multiplicity > 1 or unrestricted:
        try:
            out["spin_square"] = float(_cpu("spin_square").spin_square()[0])
        except Exception as exc:
            logger.debug("<S^2> extraction failed (non-fatal): %s", exc)
    return out


def run_in_session(
    molecule: Molecule,
    method: str = "RHF",
    basis: str = "6-31G",
    verbose: int = 4,
    progress_stream: Optional[IO[str]] = None,
    solvent: Optional[str] = None,
    checkpoint: Optional[Any] = None,
    warm_start: bool = True,
    scf_rescue: bool = True,
    stability_check: bool = False,
    broken_symmetry: Optional[Dict[str, Any]] = None,
) -> SessionResult:
    """
    Run a quantum chemistry calculation in the current kernel using PySCF.

    Returns a :class:`SessionResult` with structured data — energy,
    HOMO-LUMO gap, convergence status — rather than requiring callers to
    parse PySCF stdout.

    PySCF's verbose log is routed to *progress_stream* (or ``sys.stdout``
    if not provided) so live SCF iteration output can still be displayed in a
    Jupyter widget by passing a stream-backed output widget.

    Args:
        molecule: Validated :class:`~quantui.molecule.Molecule` object.
        method: SCF method — ``'RHF'`` for closed-shell molecules or
            ``'UHF'`` for open-shell / radical species.  Default: ``'RHF'``.
        basis: Basis set name as recognised by PySCF (e.g. ``'STO-3G'``,
            ``'6-31G'``, ``'6-31G*'``, ``'cc-pVDZ'``).  Default: ``'6-31G'``.
        verbose: PySCF verbosity level (0 = silent … 9 = very detailed).
            Level 3 prints per-iteration SCF energies; level 4 adds
            convergence diagnostics.  Default: 4.
        progress_stream: Optional writable text stream.  All PySCF output
            during the calculation is written here.  Pass a widget-backed
            stream (e.g. ``_WidgetStream``) in the notebook for live display;
            leave ``None`` to write to ``sys.stdout``.
        checkpoint: Optional :class:`~quantui.checkpoint.Checkpoint`. When
            given, PySCF writes its SCF chkfile into the checkpoint directory
            so a later run of the same system can warm-start from this run's
            converged density.
        warm_start: Whether to look for an existing chkfile from a compatible
            earlier run and use its density as the initial guess. Compatible
            means same atoms, charge, multiplicity, method and basis —
            **geometry may differ**, since a density from a nearby geometry is
            a good guess (that is exactly what a geometry optimization relies
            on internally). Ignored when no such chkfile exists.
        scf_rescue: Whether to automatically retry a non-converged SCF
            through the shared rescue helper (see
            :mod:`quantui.scf_robust`) — same-basis bootstrap, then a
            level-shift fallback. Default ``True``; a batch/reproducibility
            caller can pass ``False`` to see the plain PySCF result as-is.
        stability_check: After convergence, check the SCF for internal (and,
            for RHF/RKS, RHF→UHF external) instabilities; an internal one is
            followed to the lower solution (see :mod:`quantui.scf_stability`).
        broken_symmetry: ``{"flip_atoms": [0-based indices],
            "high_spin_multiplicity": int}``: converge that high-spin state,
            swap α/β density on the listed atoms and start the requested
            (lower-spin) calculation from it. Forces an unrestricted
            (UHF/UKS) calculation; not for MP2/CCSD.

    Returns:
        :class:`SessionResult` containing energy, HOMO-LUMO gap, convergence
        information, and metadata.

    Raises:
        ImportError: If PySCF is not installed.
        ValueError: If an unsupported method is requested.
        RuntimeError: If PySCF raises an unexpected exception during the
            calculation (original exception is chained).
    """
    # --- Dependency check ---
    try:
        from pyscf import dft, gto, scf
    except ImportError as exc:
        raise ImportError(
            "PySCF is not installed — cannot run in-session calculations.\n"
            "  conda install -c conda-forge pyscf\n"
            "Note: PySCF is Linux / macOS / WSL only."
        ) from exc

    stream: IO[str] = progress_stream if progress_stream is not None else sys.stdout

    # Capture C-level (fd-2) stderr from libcint / BLAS
    # / LAPACK and relay it to ``stream`` on exit. Without this wrapper, the
    # bytes surface as red text above the cell output in Voilà / Jupyter.
    # POSIX-only; no-op on Windows. See quantui/c_stderr.py for design.
    from quantui.c_stderr import capture_c_stderr

    with capture_c_stderr(stream):
        return _run_session_calc_body(
            molecule=molecule,
            method=method,
            basis=basis,
            verbose=verbose,
            progress_stream=progress_stream,
            solvent=solvent,
            checkpoint=checkpoint,
            warm_start=warm_start,
            scf_rescue=scf_rescue,
            stability_check=stability_check,
            broken_symmetry=broken_symmetry,
            _dft=dft,
            _gto=gto,
            _scf=scf,
            stream=stream,
        )


def _prepare_scf_checkpoint(
    mf: Any,
    *,
    molecule: Molecule,
    method: str,
    basis: str,
    checkpoint: Optional[Any],
    warm_start: bool,
    stream: Optional[IO[str]] = None,
) -> Optional[Any]:
    """Wire PySCF's chkfile to *checkpoint* and return a warm-start density.

    Returns the initial-guess density matrix to hand to ``mf.kernel``, or
    ``None`` to let PySCF build its own guess.

    Every step is guarded independently. A warm start is an optimisation, not
    a requirement: a missing, stale, or unreadable chkfile, a PySCF version
    without ``from_chk``, or a GPU-migrated object that doesn't accept a
    chkfile attribute must all end in a normal calculation rather than an
    error. That is why this returns ``None`` liberally instead of raising.
    """
    # Where this run's density gets written, so a later run can reuse it.
    if checkpoint is not None:
        try:
            checkpoint.dir.mkdir(parents=True, exist_ok=True)
            mf.chkfile = str(checkpoint.scf_chkfile)
        except Exception as exc:  # noqa: BLE001 — optional persistence
            logger.debug("could not set SCF chkfile: %s", exc)

    if not warm_start:
        return None

    try:
        from .checkpoint import CalcIdentity, find_warm_start_chkfile

        identity = CalcIdentity.from_molecule(
            molecule, calc_type="single_point", method=method, basis=basis
        )
        source = find_warm_start_chkfile(identity)
    except Exception as exc:  # noqa: BLE001 — discovery is best-effort
        logger.debug("warm-start lookup failed: %s", exc)
        return None

    if source is None:
        return None
    # Don't warm-start from the file this run is about to overwrite: at best
    # it is this same calculation's previous attempt, at worst a partial write
    # from the run that just crashed.
    if checkpoint is not None and source == checkpoint.scf_chkfile:
        return None

    from_chk = getattr(mf, "from_chk", None)
    if from_chk is None:
        return None
    try:
        dm0 = from_chk(str(source))
    except Exception as exc:  # noqa: BLE001 — a bad guess is not a failure
        logger.debug("warm start from %s failed: %s", source, exc)
        return None

    if stream is not None:
        try:
            # Named source, not just "a previous run": the SCF iteration count
            # in this log is only interpretable if the reader knows which
            # density it started from.
            stream.write(
                f"\n♻  Warm start — initial guess read from {source}\n"
                "   (SCF iteration count reflects this starting density, "
                "not a from-scratch guess)\n"
            )
        except Exception:  # noqa: BLE001 — cleanup (stream may be closed)
            pass
    return dm0


def _run_session_calc_body(
    *,
    molecule: Molecule,
    method: str,
    basis: str,
    verbose: int,
    progress_stream: Optional[IO[str]],
    solvent: Optional[str],
    checkpoint: Optional[Any] = None,
    warm_start: bool = True,
    scf_rescue: bool = True,
    stability_check: bool = False,
    broken_symmetry: Optional[Dict[str, Any]] = None,
    _dft: Any,
    _gto: Any,
    _scf: Any,
    stream: IO[str],
) -> SessionResult:
    """Inner body of :func:`run_session_calc` — see public docstring.

    Split out so the public entry can wrap the C-heavy work in the
    ``capture_c_stderr`` context manager without re-indenting ~150 lines.
    Imports of ``pyscf`` are passed through so the dependency check stays
    in the public entry (where its ImportError can reach the user via
    Python's normal stderr).
    """
    dft, gto, scf = _dft, _gto, _scf

    # --- Validate method ---
    from . import config as _config

    if method.upper() not in [m.upper() for m in _config.SUPPORTED_METHODS]:
        raise ValueError(
            f"Unsupported method '{method}'. "
            f"Supported: {', '.join(_config.SUPPORTED_METHODS)}"
        )

    # --- Build PySCF Mole object ---
    from .inorganic_guards import ecp_for_basis

    mol = gto.Mole()
    mol.atom = molecule.to_pyscf_format()
    mol.basis = basis
    # LANL2DZ / def2 bundle an ECP for heavy elements that PySCF applies only
    # when mol.ecp is set too; without it the metal runs all-electron on a
    # valence basis (garbage energies/gradients). Empty for all-electron sets.
    mol.ecp = ecp_for_basis(basis, molecule.atoms)
    mol.charge = molecule.charge
    mol.spin = molecule.multiplicity - 1
    mol.verbose = verbose
    mol.stdout = stream
    build_mole(mol)

    # --- Select SCF method ---
    method_upper = method.upper()
    if broken_symmetry and method_upper in ("MP2", "CCSD", "CCSD(T)"):
        raise ValueError(
            "A broken-symmetry start needs an unrestricted HF or DFT "
            f"calculation; {method} uses a restricted reference."
        )
    # A broken-symmetry start is an unrestricted calculation even for a
    # singlet (that is its point: alpha and beta localize on different atoms).
    _force_unrestricted = bool(broken_symmetry)

    dispersion_applied: Optional[bool] = None
    if method_upper == "RHF" and _force_unrestricted:
        mf = scf.UHF(mol)
        scf_variant = type(mf).__name__
    elif method_upper == "RHF":
        mf = scf.RHF(mol)
        scf_variant = type(mf).__name__
    elif method_upper == "UHF":
        mf = scf.UHF(mol)
        scf_variant = type(mf).__name__
    elif method_upper == "MP2":
        # ``scf.RHF(mol)`` is a factory: for a closed-shell molecule
        # (mol.spin == 0) it returns a true RHF object; for an open-shell
        # molecule it auto-dispatches to ROHF instead (verified against
        # PySCF's own factory behavior — this is not a QuantUI branch).
        # ``mp.MP2(mf)`` below then further auto-dispatches: RMP2 on an
        # RHF reference, UMP2 (ROHF-based) on an ROHF reference. Both are
        # standard, well-defined methods; MP2 is not restricted to
        # closed-shell input here.
        mf = scf.RHF(mol)
        scf_variant = type(mf).__name__
    elif method_upper in ("CCSD", "CCSD(T)"):
        # Same auto-dispatch as MP2 above: scf.RHF(mol) yields RHF for
        # closed-shell input and ROHF for open-shell input, and
        # cc.CCSD(mf) below correspondingly dispatches to RCCSD or
        # ROHF-based UCCSD. The correlation energy (and optional
        # perturbative-triples correction) is added post-SCF below.
        mf = scf.RHF(mol)
        scf_variant = type(mf).__name__
    else:
        # DFT: resolve alias then auto-select RKS / UKS. ``resolve_xc`` maps
        # display names to LibXC; ``maybe_apply_d3`` adds PBE-D3's D3 or
        # wB97X-D's own dispersion term (see _XC_ALIAS).
        if mol.spin == 0 and not _force_unrestricted:
            mf = dft.RKS(mol)
        else:
            mf = dft.UKS(mol)
        # Capture the real dispatched class name ("RKS"/
        # "UKS") HERE, before ``maybe_apply_d3`` can wrap/rename it (D3's
        # wrapper class name is not guaranteed to preserve the base class's
        # ``__name__``). The restricted/unrestricted choice is fully
        # automatic from multiplicity — correctly so, never a user toggle —
        # but nothing in the UI used to say which one actually ran; a
        # student running Lab 2's six-metal series (5/6 open-shell) asked
        # the instructor directly whether QuantUI even supported UKS.
        scf_variant = type(mf).__name__
        mf.xc = resolve_xc(method)
        mf, dispersion_applied = maybe_apply_d3(
            mf, method, progress_stream=progress_stream
        )

    # --- Density fitting (RI), opt-in ---
    # Applied to the freshly built SCF object, BEFORE the PCM wrap and the GPU
    # offload below: gpu4pyscf manages its own fitting, and ``mf.to_gpu()`` can
    # reject an already-fitted / PCM-wrapped object. Off by default. Skipped for
    # the post-HF methods (MP2 / CCSD / CCSD(T)) — fitting their HF reference
    # would change the correlation numerics, which is out of scope for this
    # opt-in SCF speedup.
    from .density_fitting import try_density_fit as _try_density_fit

    if method_upper in ("MP2", "CCSD", "CCSD(T)"):
        density_fit_used = False
    else:
        mf, density_fit_used = _try_density_fit(mf)
        if density_fit_used and progress_stream is not None:
            try:
                progress_stream.write(
                    "\nDensity fitting (RI) active — approximate integrals\n"
                )
            except Exception:  # noqa: BLE001 — cleanup (stream may be closed)
                pass

    # --- Wrap with implicit solvent (PCM) if requested ---
    mf, _pcm_solvent = apply_pcm(mf, solvent, progress_stream=progress_stream)

    # --- Try GPU offload ---
    # Migrate the SCF object to gpu4pyscf when (a) the package is installed,
    # (b) a CUDA device is available, and (c) the method is supported.
    # Failures fall back to CPU silently — the calc still runs. The
    # ``gpu_used`` + ``gpu_name`` fields on the SessionResult carry the
    # outcome so the UI can show which device produced the numbers.
    from .gpu_offload import try_to_gpu as _try_to_gpu

    mf, gpu_used, gpu_name = _try_to_gpu(mf, method_upper)
    if gpu_used and progress_stream is not None:
        try:
            progress_stream.write(f"\nGPU offload active — running on {gpu_name}\n")
        except Exception:  # noqa: BLE001 — cleanup (progress stream may be closed)
            pass

    # --- Cooperative cancellation ---
    # Attach the run's cancel predicate (carried on the progress stream) to
    # the SCF callback so a Cancel click stops between SCF cycles even when the
    # calc is running with sparse/no streamed output.
    from .cancellation import attach_scf_cancel_callback, cancel_check_from_stream
    from .log_utils import emit_status

    _cancel_check = cancel_check_from_stream(stream)
    attach_scf_cancel_callback(mf, _cancel_check)

    # --- Checkpoint / warm start ---
    # Persist this run's converged density, and start from an earlier one when
    # a compatible chkfile exists. Both halves are best-effort: a checkpoint
    # problem must never stop a calculation that would otherwise run, so every
    # failure here degrades to "no warm start" rather than raising.
    _dm0 = _prepare_scf_checkpoint(
        mf,
        molecule=molecule,
        method=method,
        basis=basis,
        checkpoint=checkpoint,
        # A broken-symmetry start replaces any warm-start density.
        warm_start=warm_start and not broken_symmetry,
        stream=stream,
    )
    broken_symmetry_info: Optional[Dict[str, Any]] = None
    if broken_symmetry:
        _dm0, broken_symmetry_info = _broken_symmetry_start(
            mol, mf, method, broken_symmetry, scf_rescue=scf_rescue, stream=stream
        )

    # --- Run SCF ---
    # Every attempt goes through run_scf_with_rescue instead of
    # a bare mf.kernel() — a non-converged result is automatically retried
    # through a same-basis bootstrap, then a level-shift fallback, before
    # being reported as-is. A calculation that converges on the first try is
    # completely unaffected (zero extra SCF passes).
    from .scf_robust import run_scf_with_rescue

    emit_status(stream, "Running SCF…")
    if _dm0 is not None:
        try:
            energy_hartree = float(
                run_scf_with_rescue(mf, dm0=_dm0, rescue=scf_rescue, stream=stream)
            )
        except Exception as warm_exc:
            # A warm start is an optimisation, not a requirement:
            # a warm-start-specific failure (a GPU-migrated mean-field
            # rejecting a host/numpy density, or a loadable-but-incompatible
            # chkfile density) must degrade to a scratch guess, not hard-fail
            # an otherwise-fine calculation.
            logger.warning(
                "Warm-start dm0 rejected by SCF kernel, retrying from a scratch "
                "guess: %s",
                warm_exc,
            )
            emit_status(stream, "Warm start failed — retrying from scratch guess…")
            _dm0 = None
    if _dm0 is None:
        try:
            energy_hartree = float(
                run_scf_with_rescue(mf, rescue=scf_rescue, stream=stream)
            )
        except Exception as exc:
            raise RuntimeError(
                f"PySCF calculation failed for {molecule.get_formula()} "
                f"({method}/{basis}): {exc}"
            ) from exc

    # Post-HF work (MP2/CCSD/CCSD(T)) needs a converged
    # reference; running it on an unconverged SCF's orbitals produces a
    # correlation "correction" on top of a wrong Hamiltonian, not a small
    # numerical difference. Checked once, right after the reference SCF,
    # before any post-HF method is even attempted.
    scf_converged = bool(getattr(mf, "converged", False))

    # --- Optional SCF stability analysis ---
    scf_stability: Optional[Dict[str, Any]] = None
    if stability_check:
        if gpu_used:
            scf_stability = {
                "checked": False,
                "message": "Stability not checked: not available for GPU runs.",
            }
        else:
            from .scf_stability import check_stability

            emit_status(stream, "Checking SCF stability…")
            mf, _stab = check_stability(mf, rescue=scf_rescue, stream=stream)
            scf_stability = _stab.to_dict()
            energy_hartree = float(mf.e_tot)
            scf_converged = bool(getattr(mf, "converged", False))

    # --- MP2 correlation energy (post-HF) ---
    mp2_correlation_hartree: Optional[float] = None
    if method_upper == "MP2":
        if not scf_converged:
            emit_status(
                stream,
                "Skipping MP2 — reference SCF did not converge.",
            )
        else:
            try:
                from pyscf import mp as _mp

                emit_status(stream, "Running MP2 correlation…")
                _mp2 = _mp.MP2(mf)
                # verbose=5 surfaces integral-transform / kernel milestones for
                # the live status label during the correlation step.
                _mp2.verbose = 5
                _mp2.stdout = stream
                _e_corr, _ = _mp2.kernel()
                mp2_correlation_hartree = float(_e_corr)
                energy_hartree += float(_e_corr)
            except Exception as exc:
                raise RuntimeError(
                    f"MP2 correction failed for {molecule.get_formula()}: {exc}"
                ) from exc

    # --- Coupled cluster correlation ---
    # CCSD adds singles + doubles excitations on top of the RHF reference;
    # CCSD(T) adds a perturbative-triples correction on top of CCSD. Both
    # report their corrections as separate result fields so the UI can
    # show the HF reference + correlation breakdown (mirrors the MP2 path).
    ccsd_correlation_hartree: Optional[float] = None
    ccsd_t_correction_hartree: Optional[float] = None
    # CCSD's own amplitude convergence, tracked separately from
    # the HF reference's. The old code accepted _ccsd_obj.kernel()'s
    # correlation energy unconditionally and never checked
    # _ccsd_obj.converged, so a real one-iteration-limited non-convergence
    # (verified: energy -75.007987575 Eh, converged=False) was reported as
    # converged=True (from the HF reference alone). CCSD(T) also used to
    # proceed to the triples correction regardless of CCSD's convergence.
    cc_converged: Optional[bool] = None
    if method_upper in ("CCSD", "CCSD(T)"):
        if not scf_converged:
            emit_status(
                stream,
                "Skipping CCSD — reference SCF did not converge.",
            )
        else:
            try:
                from pyscf import cc as _cc

                emit_status(stream, "Running CCSD correlation…")
                _ccsd_obj = _cc.CCSD(mf)
                _ccsd_obj.verbose = 4
                _ccsd_obj.stdout = stream
                _e_corr_ccsd, _t1, _t2 = _ccsd_obj.kernel()
                cc_converged = bool(getattr(_ccsd_obj, "converged", False))
                ccsd_correlation_hartree = float(_e_corr_ccsd)
                energy_hartree += float(_e_corr_ccsd)
            except Exception as exc:
                raise RuntimeError(
                    f"CCSD correction failed for {molecule.get_formula()}: {exc}"
                ) from exc
            if method_upper == "CCSD(T)":
                if not cc_converged:
                    emit_status(
                        stream,
                        "Skipping CCSD(T) triples — CCSD amplitudes did "
                        "not converge.",
                    )
                else:
                    try:
                        emit_status(stream, "Computing CCSD(T) triples…")
                        _ccsd_obj.verbose = 4
                        _ccsd_obj.stdout = stream
                        _e_t = _ccsd_obj.ccsd_t()
                        ccsd_t_correction_hartree = float(_e_t)
                        energy_hartree += float(_e_t)
                    except Exception as exc:
                        raise RuntimeError(
                            f"CCSD(T) triples correction failed "
                            f"for {molecule.get_formula()}: {exc}"
                        ) from exc

    # --- Extract results from the mean-field object ---
    # Overall convergence must reflect every stage that ran:
    # the HF reference, and (when requested) CCSD's own amplitude solve.
    # A method that needed CC and didn't get a converged one is not a
    # converged result, regardless of what the HF reference alone did.
    converged = scf_converged
    if method_upper in ("CCSD", "CCSD(T)"):
        converged = scf_converged and bool(cc_converged)
    n_iterations = int(getattr(mf, "cycles", -1))

    homo_lumo_gap_ev: Optional[float] = None
    try:
        # Route through _host_array: on a GPU-offloaded run mf.mo_occ /
        # mo_energy are CuPy arrays, and the old ``np.array(mo_occ_ref)`` here
        # raised (silently → gap None). Same CuPy fix the MO-array extraction
        # below already had; this block was overlooked.
        # UHF/UKS: (2, n_mo) -- the gap spans both spin channels.
        _gap_ha = homo_lumo_gap_hartree(
            _host_array(mf.mo_energy), _host_array(mf.mo_occ)
        )
        if _gap_ha is not None:
            homo_lumo_gap_ev = float(_gap_ha * HARTREE_TO_EV)
    except Exception as exc:
        logger.debug("HOMO-LUMO gap extraction failed (non-fatal): %s", exc)

    # Populations, dipole, ⟨S²⟩ and MO arrays — shared with Frequency and
    # TD-DFT; see ground_state_analysis.
    _gs = ground_state_analysis(
        mf, molecule, basis, label=f"{method}/{basis}", gpu_used=gpu_used
    )
    mulliken_charges = _gs["mulliken_charges"]
    npa_charges = _gs["npa_charges"]
    bond_orders = _gs["bond_orders"]
    dipole_moment_debye = _gs["dipole_moment_debye"]
    dipole_vector_debye = _gs["dipole_vector_debye"]
    spin_square = _gs["spin_square"]
    _mo_energy_ha_arr = _gs["mo_energy_hartree"]
    _mo_occ_arr = _gs["mo_occ"]
    _mo_coeff_arr = _gs["mo_coeff"]
    _pyscf_mol_atom = _gs["pyscf_mol_atom"]
    _pyscf_mol_basis = _gs["pyscf_mol_basis"]

    formula = molecule.get_formula()
    logger.info(
        "Session calculation: %s %s/%s  E=%.8f Ha  converged=%s  iters=%d",
        formula,
        method,
        basis,
        energy_hartree,
        converged,
        n_iterations,
    )

    return SessionResult(
        energy_hartree=energy_hartree,
        homo_lumo_gap_ev=homo_lumo_gap_ev,
        converged=converged,
        n_iterations=n_iterations,
        method=method,
        basis=basis,
        formula=formula,
        atom_symbols=list(molecule.atoms),
        mulliken_charges=mulliken_charges,
        npa_charges=npa_charges,
        bond_orders=bond_orders,
        dipole_moment_debye=dipole_moment_debye,
        dipole_vector_debye=dipole_vector_debye,
        mp2_correlation_hartree=mp2_correlation_hartree,
        ccsd_correlation_hartree=ccsd_correlation_hartree,
        ccsd_t_correction_hartree=ccsd_t_correction_hartree,
        cc_converged=cc_converged,
        gpu_used=gpu_used,
        gpu_name=gpu_name,
        density_fit=density_fit_used,
        dispersion_applied=dispersion_applied,
        solvent=_pcm_solvent,
        spin_square=spin_square,
        multiplicity=int(molecule.multiplicity),
        mo_energy_hartree=_mo_energy_ha_arr,
        mo_occ=_mo_occ_arr,
        mo_coeff=_mo_coeff_arr,
        pyscf_mol_atom=_pyscf_mol_atom,
        pyscf_mol_basis=_pyscf_mol_basis,
        scf_rescue_stage=getattr(mf, "scf_rescue_stage", "none"),
        scf_variant=scf_variant,
        scf_stability=scf_stability,
        broken_symmetry=broken_symmetry_info,
    )


def _broken_symmetry_start(
    mol: Any,
    mf: Any,
    method: str,
    spec: Dict[str, Any],
    *,
    scf_rescue: bool,
    stream: IO[str],
) -> Tuple[Any, Dict[str, Any]]:
    """Converge the high-spin state and return a broken-symmetry ``dm0``.

    *spec*: ``{"flip_atoms": [0-based], "high_spin_multiplicity": int}``.
    The high-spin calculation uses the same method, basis and ECPs as *mf*
    (no solvent, no density fitting: it only supplies a starting density).
    """
    from .log_utils import emit_status
    from .scf_robust import run_scf_with_rescue
    from .scf_stability import broken_symmetry_density

    flip = [int(i) for i in spec.get("flip_atoms") or []]
    if not flip or any(i < 0 or i >= mol.natm for i in flip):
        raise ValueError("Broken-symmetry start: invalid atom list.")
    hs_mult = int(spec.get("high_spin_multiplicity") or 0)
    if hs_mult <= mol.spin + 1 or (hs_mult - 1 - mol.spin) % 2:
        raise ValueError(
            "Broken-symmetry start: the high-spin multiplicity must be higher "
            f"than the calculation's ({mol.spin + 1}) by an even number of "
            "unpaired electrons (e.g. 1 -> 3, 2 -> 4)."
        )
    hs_mol = mol.copy()
    hs_mol.spin = hs_mult - 1
    hs_mol.build(False, False)
    hs_mf = mf.__class__(hs_mol)
    if hasattr(mf, "xc"):
        hs_mf.xc = mf.xc
    hs_mf.verbose = mol.verbose
    hs_mf.stdout = stream
    emit_status(stream, f"Broken-symmetry start: converging multiplicity {hs_mult}…")
    run_scf_with_rescue(hs_mf, rescue=scf_rescue, stream=stream)
    if not bool(getattr(hs_mf, "converged", False)):
        raise RuntimeError(
            "Broken-symmetry start: the high-spin calculation did not converge."
        )
    dm0 = broken_symmetry_density(hs_mf, flip)
    info = {
        "flip_atoms": flip,
        "high_spin_multiplicity": hs_mult,
        "high_spin_energy_hartree": float(hs_mf.e_tot),
    }
    try:
        stream.write(
            f"\nBroken-symmetry start from multiplicity {hs_mult} "
            f"(E = {float(hs_mf.e_tot):.8f} Eh), spins flipped on atoms "
            f"{', '.join(str(i + 1) for i in flip)}\n"
        )
    except Exception:  # noqa: BLE001 — closed log stream
        pass
    return dm0, info
