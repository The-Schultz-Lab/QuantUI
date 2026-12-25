"""xTB quantum engine adapter (M-XTB phase 1), run through tblite.

GFN2-xTB and GFN1-xTB are Grimme's extended tight-binding methods: a minimal
valence basis, parametrized for elements 1–86, that gives reasonable
geometries, vibrational frequencies and conformer orderings for most organic
and main-group molecules in seconds where DFT takes minutes. Absolute
energies, barriers and unusual bonding are their weak points; the usual
pattern is to optimize with xTB and refine the energy with DFT.

Phase 1 covers single points, geometry optimizations (ASE BFGS on analytic
xTB gradients, the optimizer QuantUI's PySCF path uses) and harmonic
frequencies (central finite differences of the analytic gradient, with IR
intensities from the dipole derivatives of the same displacements).

The library is tblite (LGPL-3.0, ``pip install tblite`` or conda-forge
``tblite-python``), the maintained successor of xtb-python. The engine is
offered only where ``import tblite`` succeeds, and ``auto`` never picks it.

Conventions:

* the method carries its own minimal basis, so the request's basis is the
  single label :data:`XTB_BASIS`;
* open shells use the number of unpaired electrons (multiplicity − 1) in a
  spin-restricted SCC with Fermi smearing at 300 K (xtb's default); no spin
  polarization;
* charges are xTB's Mulliken charges, bond orders its Mayer (Wiberg-type)
  bond orders, the dipole the SCC density's (Debye, input frame);
* xTB has no orbital coefficients in a basis PySCF knows, so the isosurface
  panel says "unavailable"; orbital energies and occupations are kept.
"""

from __future__ import annotations

import importlib.util
import math
import sys
import threading
import time
from typing import IO, Any, List, Optional, Tuple

from .base import (
    EngineCapabilities,
    EngineRequest,
    EngineResult,
    EngineUnavailableError,
    QuantumEngine,
    UnsupportedCapabilityError,
)

_AVAILABLE = importlib.util.find_spec("tblite") is not None
_ASE_AVAILABLE = importlib.util.find_spec("ase") is not None

#: QuantUI method name -> tblite method string.
XTB_METHODS: Tuple[str, ...] = ("GFN2-xTB", "GFN1-xTB")
#: The basis label an xTB request carries (the method's own minimal basis).
XTB_BASIS = "built-in"
#: Heaviest element GFN1/GFN2 are parametrized for (radon).
XTB_MAX_Z = 86

_CALC_TYPES = ("single_point", "geometry_opt", "frequency")

_HARTREE_TO_EV = 27.211386245988
_BOHR_TO_ANGSTROM = 0.529177210903
_AU_TO_DEBYE = 2.541746473
# √(Eh / (bohr² · amu)) / (2π c), in cm⁻¹: a mass-weighted Hessian eigenvalue
# in Eh/(bohr²·amu) to a harmonic wavenumber.
_AU_TO_CM1 = math.sqrt(
    4.3597447222071e-18 / (5.29177210903e-11**2 * 1.66053906660e-27)
) / (2.0 * math.pi * 2.99792458e10)
# IR intensity: (D/Å)²/amu → km/mol, as quantui.freq_calc uses; one atomic
# unit of dipole derivative (e) is 4.80320471 D/Å.
_KM_MOL_PER_E2_AMU = 42.255 * 4.80320471**2
_CM1_TO_HARTREE = 1.0 / 219474.6313632

#: Central-difference step for the numerical Hessian (Bohr), xtb's default.
FD_STEP_BOHR = 0.005
#: SCC accuracy for the Hessian displacements (tblite: smaller is tighter).
_FD_ACCURACY = 0.1

# tblite keeps no global state, but one run at a time keeps the live log
# readable and the CPU free for the kernel.
_RUN_LOCK = threading.Lock()


def is_xtb_available() -> bool:
    """True when tblite (the xTB library) is importable."""
    return _AVAILABLE


def _tblite_version() -> str:
    if not _AVAILABLE:
        return ""
    try:
        import importlib.metadata as im

        return im.version("tblite")
    except Exception:  # noqa: BLE001 — conda builds may ship no dist-info
        return "unknown"


class XtbEngine:
    """tblite adapter: GFN2/GFN1-xTB single point, optimization, frequencies."""

    @property
    def engine_id(self) -> str:
        return "xtb"

    def capabilities(self) -> EngineCapabilities:
        calc_types = _CALC_TYPES if _ASE_AVAILABLE else ("single_point", "frequency")
        return EngineCapabilities(
            engine_id="xtb",
            display_name="xTB",
            supported_calc_types=calc_types,
            supported_methods=XTB_METHODS,
            supported_basis_sets=(XTB_BASIS,),
            supports_solvent=False,
            supports_checkpoint_warm_start=False,
            supports_gpu=False,
            supports_post_hf=False,
            supports_orbital_export=False,
            platform_notes=(
                "Semiempirical GFN2-xTB and GFN1-xTB (tblite): single points, "
                "geometry optimizations and frequencies in seconds, for "
                "elements up to radon. Good geometries and frequencies; "
                "check energies and barriers with DFT. Implicit solvent, GPU, "
                "checkpoints and orbital isosurfaces are not available with "
                "xTB. Install with pip install tblite."
            ),
            max_atoms_recommended=500,
            version=_tblite_version(),
        )

    # ------------------------------------------------------------------ run
    def run(self, request: EngineRequest) -> EngineResult:
        self._validate_request(request)
        atoms, coordinates = _molecule_arrays(request.molecule)
        numbers = _atomic_numbers(atoms)
        _check_electrons(numbers, request.charge, request.multiplicity)
        try:
            from tblite.interface import Calculator  # noqa: F401
        except (ImportError, OSError) as exc:
            raise EngineUnavailableError(
                f"tblite could not be imported: {exc}",
                user_message=(
                    "xTB (tblite) is installed but could not start. Reinstall "
                    "it with pip install tblite and restart the kernel."
                ),
            ) from exc
        handler = {
            "single_point": self._run_single_point,
            "geometry_opt": self._run_geometry_opt,
            "frequency": self._run_frequency,
        }[request.calc_type]
        stream = request.progress_stream or sys.stdout
        with _RUN_LOCK:
            _write(
                stream,
                f"\nxTB (tblite {_tblite_version()}) — {request.method}, "
                f"charge {request.charge}, multiplicity {request.multiplicity}, "
                f"{len(atoms)} atoms\n",
            )
            try:
                return handler(request, atoms, numbers, coordinates, stream)
            except Exception as exc:  # noqa: BLE001 — normalize tblite failures
                _write(stream, f"\nxTB failed: {type(exc).__name__}: {exc}\n")
                return _error_result(request, atoms, exc, self.engine_id)

    # ---------------------------------------------------------- single point
    def _run_single_point(
        self,
        request: EngineRequest,
        atoms: List[str],
        numbers: List[int],
        coordinates: List[List[float]],
        stream: IO[str],
    ) -> EngineResult:
        start = time.perf_counter()
        point = _XtbPoint(request, numbers)
        res = point.compute(coordinates)
        native = _session_result(request, atoms, coordinates, res)
        _write(
            stream,
            f"Single point: E = {native.energy_hartree:.10f} Eh "
            f"({time.perf_counter() - start:.2f} s)\n",
        )
        return _success(request, native, native.homo_lumo_gap_ev, [])

    # --------------------------------------------------------- geometry opt
    def _run_geometry_opt(
        self,
        request: EngineRequest,
        atoms: List[str],
        numbers: List[int],
        coordinates: List[List[float]],
        stream: IO[str],
    ) -> EngineResult:
        import numpy as np
        from ase import Atoms
        from ase.calculators.calculator import Calculator as AseCalculator
        from ase.calculators.calculator import all_changes
        from ase.constraints import FixAtoms
        from ase.optimize import BFGS

        from quantui.cancellation import cancel_check_from_stream, raise_if_cancelled
        from quantui.molecule import Molecule
        from quantui.optimizer import (
            DEFAULT_FMAX,
            DEFAULT_OPT_STEPS,
            OptimizationResult,
        )

        fmax = _positive_float(request.options.get("fmax"), default=DEFAULT_FMAX)
        steps = _positive_int(request.options.get("steps"), default=DEFAULT_OPT_STEPS)
        frozen = sorted({int(i) for i in request.options.get("frozen_atoms") or []})
        cancel_check = cancel_check_from_stream(stream)
        point = _XtbPoint(request, numbers)

        class _XtbAse(AseCalculator):
            implemented_properties = ["energy", "forces"]

            def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):  # type: ignore[no-untyped-def]
                super().calculate(atoms, properties, system_changes)
                raise_if_cancelled(cancel_check)
                res = point.compute(self.atoms.positions.tolist())
                self.results["energy"] = float(res.get("energy")) * _HARTREE_TO_EV
                grad = np.asarray(res.get("gradient"), dtype=float)
                self.results["forces"] = -grad * (_HARTREE_TO_EV / _BOHR_TO_ANGSTROM)

        ase_atoms = Atoms(symbols=atoms, positions=coordinates)
        if frozen:
            ase_atoms.set_constraint(FixAtoms(indices=frozen))
        ase_atoms.calc = _XtbAse()

        frames: List[Molecule] = []
        energies: List[float] = []

        def _record() -> None:
            e_h = float(ase_atoms.get_potential_energy()) / _HARTREE_TO_EV
            forces = ase_atoms.get_forces()
            fnow = float(np.sqrt((forces**2).sum(axis=1)).max()) if len(forces) else 0.0
            frames.append(
                Molecule(
                    atoms=list(atoms),
                    coordinates=ase_atoms.positions.tolist(),
                    charge=request.charge,
                    multiplicity=request.multiplicity,
                )
            )
            energies.append(e_h)
            _write(
                stream,
                f"  step {len(frames) - 1:4d}   E = {e_h:.10f} Eh   "
                f"max force = {fnow:.4f} eV/Å\n",
            )

        _write(
            stream,
            f"Geometry optimization (ASE BFGS, fmax {fmax} eV/Å, "
            f"up to {steps} steps"
            + (f", {len(frozen)} frozen atoms" if frozen else "")
            + ")\n",
        )
        start = time.perf_counter()
        opt = BFGS(ase_atoms, logfile=None)
        opt.attach(_record, interval=1)
        converged = bool(opt.run(fmax=fmax, steps=steps))
        warnings: List[str] = []
        if not converged:
            warnings.append(
                f"xTB geometry optimization did not converge within {steps} steps."
            )
        _write(
            stream,
            f"Optimization {'converged' if converged else 'did NOT converge'} in "
            f"{len(frames) - 1} steps ({time.perf_counter() - start:.2f} s)\n",
        )

        final_coords = ase_atoms.positions.tolist()
        final = Molecule(
            atoms=list(atoms),
            coordinates=final_coords,
            charge=request.charge,
            multiplicity=request.multiplicity,
        )
        sp = _session_result(request, atoms, final_coords, point.compute(final_coords))
        native = OptimizationResult(
            molecule=final,
            trajectory=frames or [final],
            energies_hartree=energies or [sp.energy_hartree],
            converged=converged,
            n_steps=max(len(frames) - 1, 0),
            method=request.method,
            basis=request.basis,
            formula=sp.formula,
            mo_energy_hartree=sp.mo_energy_hartree,
            mo_occ=sp.mo_occ,
            frozen_atoms=frozen,
            atom_symbols=sp.atom_symbols,
            mulliken_charges=sp.mulliken_charges,
            bond_orders=sp.bond_orders,
            dipole_moment_debye=sp.dipole_moment_debye,
            dipole_vector_debye=sp.dipole_vector_debye,
            engine_id=self.engine_id,
        )
        result = _success(request, native, sp.homo_lumo_gap_ev, warnings)
        result.n_iterations = native.n_steps
        return result

    # ------------------------------------------------------------ frequency
    def _run_frequency(
        self,
        request: EngineRequest,
        atoms: List[str],
        numbers: List[int],
        coordinates: List[List[float]],
        stream: IO[str],
    ) -> EngineResult:
        import numpy as np

        from quantui.cancellation import cancel_check_from_stream, raise_if_cancelled
        from quantui.freq_calc import FreqResult

        cancel_check = cancel_check_from_stream(stream)
        point = _XtbPoint(request, numbers, accuracy=_FD_ACCURACY)
        res0 = point.compute(coordinates)
        sp = _session_result(request, atoms, coordinates, res0)

        n = len(atoms)
        x0 = np.asarray(coordinates, dtype=float).ravel() / _BOHR_TO_ANGSTROM
        hessian = np.zeros((3 * n, 3 * n))
        dipole_deriv = np.zeros((3 * n, 3))
        start = time.perf_counter()
        _write(
            stream,
            f"Numerical Hessian: {6 * n} gradients (central differences, "
            f"step {FD_STEP_BOHR} Bohr)\n",
        )
        for k in range(3 * n):
            raise_if_cancelled(cancel_check)
            grads, dips = [], []
            for sign in (1.0, -1.0):
                x = x0.copy()
                x[k] += sign * FD_STEP_BOHR
                r = point.compute((x * _BOHR_TO_ANGSTROM).reshape(n, 3).tolist())
                grads.append(np.asarray(r.get("gradient"), dtype=float).ravel())
                dips.append(np.asarray(r.get("dipole"), dtype=float).ravel())
            hessian[k] = (grads[0] - grads[1]) / (2.0 * FD_STEP_BOHR)
            dipole_deriv[k] = (dips[0] - dips[1]) / (2.0 * FD_STEP_BOHR)
            if (k + 1) % 3 == 0:
                _write(stream, f"  atom {(k + 1) // 3}/{n} displaced\n")
        hessian = 0.5 * (hessian + hessian.T)
        _write(stream, f"Hessian done ({time.perf_counter() - start:.2f} s)\n")

        masses = _masses(numbers)
        freqs, modes, intensities = harmonic_analysis(
            hessian, masses, np.asarray(coordinates, dtype=float), dipole_deriv
        )
        warnings: List[str] = []
        if not freqs:
            warnings.append("xTB returned no vibrational modes.")
        zpve = 0.5 * sum(f for f in freqs if f > 0) * _CM1_TO_HARTREE
        thermo = None
        try:
            from quantui.freq_calc import compute_thermochemistry

            thermo = compute_thermochemistry(
                list(atoms),
                [list(map(float, c)) for c in coordinates],
                energy_hartree=float(sp.energy_hartree),
                frequencies_cm1=freqs,
                charge=request.charge,
                multiplicity=request.multiplicity,
            )
            zpve = thermo.zpve_hartree
        except Exception as exc:  # noqa: BLE001 — thermo needs PySCF; additive
            warnings.append(f"Thermochemistry unavailable: {exc}")
        native = FreqResult(
            energy_hartree=float(sp.energy_hartree),
            homo_lumo_gap_ev=sp.homo_lumo_gap_ev,
            converged=bool(freqs),
            n_iterations=sp.n_iterations,
            method=request.method,
            basis=request.basis,
            formula=sp.formula,
            frequencies_cm1=freqs,
            ir_intensities=intensities,
            zpve_hartree=float(zpve),
            thermo=thermo,
            displacements=modes,
            mo_energy_hartree=sp.mo_energy_hartree,
            mo_occ=sp.mo_occ,
            atom_symbols=sp.atom_symbols,
            mulliken_charges=sp.mulliken_charges,
            dipole_moment_debye=sp.dipole_moment_debye,
            dipole_vector_debye=sp.dipole_vector_debye,
            scf_variant=sp.scf_variant,
        )
        native.engine_id = self.engine_id  # type: ignore[attr-defined]
        return _success(request, native, sp.homo_lumo_gap_ev, warnings)

    # ------------------------------------------------------------ validate
    def _validate_request(self, request: EngineRequest) -> None:
        if request.calc_type not in self.capabilities().supported_calc_types:
            raise UnsupportedCapabilityError(
                f"xTB does not support {request.calc_type!r} yet.",
                user_message=(
                    "xTB supports Single Point, Geometry Opt and Frequency "
                    "calculations. Select PySCF for the other types."
                ),
            )
        if request.method not in XTB_METHODS:
            raise UnsupportedCapabilityError(
                f"xTB method {request.method!r} is not available.",
                user_message=(
                    f"{request.method} is not an xTB method. Choose GFN2-xTB or GFN1-xTB."
                ),
            )
        if request.basis != XTB_BASIS:
            raise UnsupportedCapabilityError(
                f"xTB uses its own basis, not {request.basis!r}.",
                user_message=(
                    "xTB methods carry their own minimal basis; no basis set "
                    "can be chosen."
                ),
            )
        if request.solvent:
            raise UnsupportedCapabilityError(
                "xTB solvent models are not enabled.",
                user_message="Implicit solvent is not available with xTB yet.",
            )


# ============================================================================
# One xTB evaluation
# ============================================================================


class _XtbPoint:
    """Energy, gradient and properties at a geometry, reusing the last SCC."""

    def __init__(
        self, request: EngineRequest, numbers: List[int], accuracy: float = 1.0
    ):
        self.method = request.method
        self.numbers = list(numbers)
        self.charge = int(request.charge)
        self.uhf = int(request.multiplicity) - 1
        self.accuracy = accuracy
        self._calc: Any = None
        self._last: Any = None

    def compute(self, coordinates_angstrom: Any) -> Any:
        import numpy as np
        from tblite.interface import Calculator

        positions = np.asarray(coordinates_angstrom, dtype=float) / _BOHR_TO_ANGSTROM
        if self._calc is None:
            self._calc = Calculator(
                self.method,
                np.asarray(self.numbers, dtype=int),
                positions,
                charge=float(self.charge),
                uhf=self.uhf,
            )
            self._calc.set("verbosity", 0)
            self._calc.set("accuracy", self.accuracy)
        else:
            self._calc.update(positions=positions)
        # Restart from the last converged SCC: fewer iterations per step.
        res = self._calc.singlepoint(self._last, copy=True) if self._last else None
        if res is None:
            res = self._calc.singlepoint()
        self._last = res
        return res


# ============================================================================
# Results
# ============================================================================


def _session_result(
    request: EngineRequest,
    atoms: List[str],
    coordinates: List[List[float]],
    res: Any,
) -> Any:
    """A :class:`SessionResult` from a tblite result."""
    import numpy as np

    from quantui.population_analysis import bond_order_pairs
    from quantui.session_calc import SessionResult

    energy = float(res.get("energy"))
    eps = np.asarray(res.get("orbital-energies"), dtype=float).ravel()
    occ = np.asarray(res.get("orbital-occupations"), dtype=float).ravel()
    n_el = int(round(float(occ.sum())))
    unpaired = int(request.multiplicity) - 1
    nbeta = (n_el - unpaired) // 2
    nalpha = n_el - nbeta
    result = SessionResult(
        energy_hartree=energy,
        homo_lumo_gap_ev=_gap_ev(eps, nalpha, nbeta),
        converged=True,
        n_iterations=-1,
        method=request.method,
        basis=request.basis,
        formula=_formula(atoms),
        scf_variant="",
        engine_id="xtb",
    )
    result.mo_energy_hartree = eps
    result.mo_occ = occ
    result.atom_symbols = list(atoms)
    result.pyscf_mol_atom = [
        (s, [float(x), float(y), float(z)]) for s, (x, y, z) in zip(atoms, coordinates)
    ]
    result.pyscf_mol_basis = None
    result.mo_coeff = None
    result.multiplicity = int(request.multiplicity)
    # D4 (GFN2) / D3 (GFN1) dispersion is part of the method.
    result.dispersion_applied = True
    try:
        result.mulliken_charges = [
            float(q) for q in np.asarray(res.get("charges")).ravel()
        ]
    except Exception:  # noqa: BLE001 — properties are additive
        pass
    try:
        dip = np.asarray(res.get("dipole"), dtype=float).ravel() * _AU_TO_DEBYE
        result.dipole_vector_debye = [float(v) for v in dip]
        result.dipole_moment_debye = float(np.linalg.norm(dip))
    except Exception:  # noqa: BLE001
        pass
    try:
        result.bond_orders = bond_order_pairs(
            _total_bond_orders(res.get("bond-orders"))
        )
    except Exception:  # noqa: BLE001
        pass
    return result


def _total_bond_orders(raw: Any) -> Any:
    """The (nat, nat) Wiberg bond orders from tblite's ``bond-orders``.

    tblite hands back its Fortran ``(nat, nat, nspin)`` array with C strides,
    so ``raw[:, :, k]`` is not spin channel k: read it back in Fortran order.
    The first channel is the total (alpha + beta) bond order, the one the
    xtb program prints; the second, for an open shell, is the spin part.
    Summing the mis-strided channels gave H2O+ one O-H bond order of 1.53
    and none for the other (the engine-parity suite found it against xtb).
    """
    import numpy as np

    bo = np.asarray(raw, dtype=float)
    if bo.ndim == 3:
        bo = bo.ravel(order="C").reshape(bo.shape, order="F")[:, :, 0]
    return bo


def _gap_ev(eps: Any, nalpha: int, nbeta: int) -> Optional[float]:
    """HOMO–LUMO gap (eV) of the aufbau filling; SOMO–LUMO for open shells.

    xTB has one orbital set: with ``nalpha >= nbeta`` electrons per spin the
    highest (singly) occupied orbital is ``nalpha - 1`` and the first empty
    one is ``nalpha``, for any number of unpaired electrons.
    """
    try:
        n_occ = max(int(nalpha), int(nbeta))
        homo_idx = n_occ - 1
        lumo_idx = n_occ
        if homo_idx < 0 or lumo_idx >= len(eps):
            return None
        return float(eps[lumo_idx] - eps[homo_idx]) * _HARTREE_TO_EV
    except (IndexError, TypeError, ValueError):
        return None


def harmonic_analysis(
    hessian: Any,
    masses: Any,
    coordinates_angstrom: Any,
    dipole_derivatives: Any = None,
) -> Tuple[List[float], List[Any], List[float]]:
    """Harmonic frequencies, normal modes and IR intensities from a Hessian.

    *hessian* is the Cartesian Hessian in Eh/Bohr², *masses* in amu,
    *dipole_derivatives* ``(3N, 3)`` in atomic units (e). Translations and
    rotations are projected out about the centre of mass (rotations as well
    off a stationary point, as PySCF's harmonic analysis does). Returns
    wavenumbers (cm⁻¹, imaginary as negative) in ascending order, unit-norm
    Cartesian displacement vectors ``(n_modes, n_atoms, 3)`` and intensities
    (km/mol; empty without dipole derivatives).
    """
    import numpy as np

    h = np.asarray(hessian, dtype=float)
    m = np.asarray(masses, dtype=float)
    xyz = np.asarray(coordinates_angstrom, dtype=float) / _BOHR_TO_ANGSTROM
    n = len(m)
    sqrt_m3: Any = np.repeat(np.sqrt(m), 3)
    hm = h / np.outer(sqrt_m3, sqrt_m3)

    com = (m[:, None] * xyz).sum(axis=0) / m.sum()
    r = xyz - com
    tr = []
    for a in range(3):
        v = np.zeros((n, 3))
        v[:, a] = 1.0
        tr.append((v * np.sqrt(m)[:, None]).ravel())
    for a in range(3):
        axis = np.zeros(3)
        axis[a] = 1.0
        tr.append((np.cross(axis, r) * np.sqrt(m)[:, None]).ravel())
    u, s, _ = np.linalg.svd(np.array(tr).T, full_matrices=True)
    n_tr = int((s > 1e-6 * s.max()).sum())
    vib_basis = u[:, n_tr:]  # orthonormal complement of translations/rotations
    if vib_basis.shape[1] == 0:
        return [], [], []
    evals, evecs = np.linalg.eigh(vib_basis.T @ hm @ vib_basis)
    modes_mw = vib_basis @ evecs  # (3N, n_vib), mass-weighted, orthonormal

    freqs = [
        float(math.copysign(math.sqrt(abs(lam)) * _AU_TO_CM1, lam)) for lam in evals
    ]
    cart = modes_mw / sqrt_m3[:, None]
    displacements = []
    for k in range(cart.shape[1]):
        v = cart[:, k]
        norm = np.linalg.norm(v)
        displacements.append((v / norm if norm > 0 else v).reshape(n, 3).tolist())
    intensities: List[float] = []
    if dipole_derivatives is not None:
        dmu = np.asarray(dipole_derivatives, dtype=float)  # (3N, 3)
        dmu_dq = cart.T @ dmu  # (n_vib, 3): e / √amu
        intensities = [float(v) for v in _KM_MOL_PER_E2_AMU * (dmu_dq**2).sum(axis=1)]
    return freqs, displacements, intensities


def _success(
    request: EngineRequest, native: Any, gap: Optional[float], warnings: List[str]
) -> EngineResult:
    return EngineResult(
        request_id=request.request_id,
        engine_id="xtb",
        status="success",
        converged=bool(native.converged),
        energy_hartree=float(native.energy_hartree),
        n_iterations=int(getattr(native, "n_iterations", -1)),
        method=request.method,
        basis=request.basis,
        formula=native.formula,
        homo_lumo_gap_ev=gap,
        warnings=list(warnings),
        native_result=native,
    )


def _error_result(
    request: EngineRequest, atoms: List[str], exc: BaseException, engine_id: str
) -> EngineResult:
    text = str(exc)
    if "converge" in text.lower():
        user = (
            "xTB could not converge this calculation. Check the charge and "
            "multiplicity, or start from a more reasonable geometry."
        )
    else:
        user = (
            "xTB could not complete this calculation. Review the live output "
            "for the error."
        )
    return EngineResult(
        request_id=request.request_id,
        engine_id=engine_id,
        status="error",
        converged=False,
        method=request.method,
        basis=request.basis,
        formula=_formula(atoms),
        error={
            "code": "XTB_CALCULATION_FAILED",
            "message": f"{type(exc).__name__}: {text}",
            "user_message": user,
            "retryable": False,
        },
    )


# ============================================================================
# Helpers
# ============================================================================


def _molecule_arrays(molecule: dict) -> Tuple[List[str], List[List[float]]]:
    atoms = molecule.get("atoms")
    coordinates = molecule.get("coordinates")
    if not isinstance(atoms, list) or not isinstance(coordinates, list):
        raise UnsupportedCapabilityError(
            "Molecule envelope needs atoms and coordinates."
        )
    if not atoms or len(atoms) != len(coordinates):
        raise UnsupportedCapabilityError(
            "Molecule atom/coordinate counts do not match."
        )
    for coord in coordinates:
        if not isinstance(coord, (list, tuple)) or len(coord) != 3:
            raise UnsupportedCapabilityError("Every atom needs three coordinates.")
    return [str(a) for a in atoms], [list(map(float, c)) for c in coordinates]


def _atomic_numbers(atoms: List[str]) -> List[int]:
    from quantui.config import ATOMIC_NUMBERS

    numbers: List[int] = []
    for symbol in atoms:
        z = ATOMIC_NUMBERS.get(symbol.strip().capitalize())
        if z is None:
            raise UnsupportedCapabilityError(f"Unknown element {symbol!r}.")
        if z > XTB_MAX_Z:
            raise UnsupportedCapabilityError(
                f"xTB has no parameters for {symbol} (Z={z}).",
                user_message=(
                    f"GFN-xTB covers elements up to radon (Z=86); {symbol} "
                    "is beyond that. Use PySCF for this molecule."
                ),
            )
        numbers.append(int(z))
    return numbers


def _check_electrons(numbers: List[int], charge: int, multiplicity: int) -> None:
    n_el = sum(numbers) - int(charge)
    unpaired = int(multiplicity) - 1
    if unpaired < 0 or n_el < unpaired or (n_el - unpaired) % 2:
        raise UnsupportedCapabilityError(
            f"{n_el} electrons cannot have multiplicity {multiplicity}.",
            user_message=(
                f"This molecule has {n_el} electrons, which does not fit "
                f"multiplicity {multiplicity}. Check the charge and multiplicity."
            ),
        )


def _masses(numbers: List[int]) -> List[float]:
    """Isotope-averaged masses (amu), as QuantUI's PySCF frequencies use."""
    try:
        from pyscf.data.elements import MASSES

        return [float(MASSES[z]) for z in numbers]
    except ImportError:
        from ase.data import atomic_masses

        return [float(atomic_masses[z]) for z in numbers]


def _write(stream: IO[str], text: str) -> None:
    stream.write(text)
    flush = getattr(stream, "flush", None)
    if callable(flush):
        try:
            flush()
        except Exception:  # noqa: BLE001
            pass


def _positive_int(value: Any, *, default: int) -> int:
    try:
        result = int(value)
    except (TypeError, ValueError):
        return default
    return result if result > 0 else default


def _positive_float(value: Any, *, default: float) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if result > 0 else default


def _formula(atoms: List[str]) -> str:
    from quantui.connectivity import hill_formula

    return str(hill_formula(list(atoms)))


def build_xtb_engine() -> Optional[QuantumEngine]:
    if not _AVAILABLE:
        return None
    return XtbEngine()


__all__ = [
    "FD_STEP_BOHR",
    "XTB_BASIS",
    "XTB_MAX_Z",
    "XTB_METHODS",
    "XtbEngine",
    "build_xtb_engine",
    "harmonic_analysis",
    "is_xtb_available",
]
