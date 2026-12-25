"""Psi4 quantum engine adapter (M-PSI4 phase 1).

Psi4 is a second full molecular engine beside PySCF. Phase 1 covers single
points, geometry optimizations and harmonic frequencies for the HF, DFT and
post-HF (MP2, CCSD, CCSD(T)) methods QuantUI offers, run in-process through
Psi4's Python API.

Conventions are chosen so a Psi4 result can be compared with PySCF's for the
same input:

* geometry in Angstrom, C1 symmetry, no recentring or reorientation (the
  dipole vector and normal modes stay in the input frame);
* spherical (5d/7f) basis functions for every basis (``puream true``), which
  is PySCF's default; Psi4 would otherwise use Cartesian d functions for the
  Pople sets;
* exact integrals (``scf_type pk``) unless density fitting is switched on;
  conventional MP2 and CC (``mp2_type conv``, ``cc_type conv``), as in PySCF;
* restricted/unrestricted chosen from the multiplicity, as in PySCF: RHF and
  closed-shell DFT stay restricted, UHF and open-shell DFT are unrestricted,
  and "RHF" (and the post-HF reference) for an open shell is ROHF.

Psi4 is conda-only (``conda install -c conda-forge psi4``); the engine is
offered only where ``import psi4`` succeeds, and ``auto`` never picks it.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
import threading
import time
from contextlib import redirect_stdout
from typing import IO, Any, Dict, List, Optional, Tuple

from quantui.cancellation import (
    CalcCancelled,
    cancel_check_from_stream,
    raise_if_cancelled,
)

from .base import (
    EngineCapabilities,
    EngineRequest,
    EngineResult,
    EngineUnavailableError,
    QuantumEngine,
    UnsupportedCapabilityError,
)

_PSI4_SPEC = importlib.util.find_spec("psi4")
_AVAILABLE = _PSI4_SPEC is not None

_HARTREE_TO_EV = 27.211386245988
_AU_TO_DEBYE = 2.541746473
_BOHR_TO_ANGSTROM = 0.529177210903

# QuantUI method name -> Psi4 method string. RHF/UHF are "scf" with the
# reference set from the method and multiplicity (see _reference()).
_METHOD_MAP: Dict[str, str] = {
    "RHF": "scf",
    "UHF": "scf",
    "B3LYP": "b3lyp",
    "PBE": "pbe",
    "PBE0": "pbe0",
    "M06-2X": "m06-2x",
    "CAM-B3LYP": "cam-b3lyp",
    "M06-L": "m06-l",
    "HSE06": "hse06",
    # Grimme D3: PBE-D3 is zero damping (PySCF path: d3zero), Psi4's "-d3".
    "PBE-D3": "pbe-d3",
    "wB97X-D3(BJ)": "wb97x-d3bj",
    "MP2": "mp2",
    "CCSD": "ccsd",
    "CCSD(T)": "ccsd(t)",
}
_D3_METHODS = frozenset({"PBE-D3", "wB97X-D3(BJ)"})
_POST_HF = frozenset({"MP2", "CCSD", "CCSD(T)"})
_HF = frozenset({"RHF", "UHF"})

# Every QuantUI basis set has a Psi4 library file of the same name.
_PSI4_BASES: Tuple[str, ...] = (
    "STO-3G",
    "3-21G",
    "6-31G",
    "6-31G*",
    "6-31+G*",
    "6-31G**",
    "6-31++G**",
    "6-311G**",
    "cc-pVDZ",
    "aug-cc-pVDZ",
    "cc-pVTZ",
    "def2-SVP",
    "def2-SVPD",
    "def2-TZVP",
)

_CALC_TYPES = ("single_point", "geometry_opt", "frequency")

# Files Psi4 writes into the working directory rather than its scratch folder
# (the timing report, and ccenergy's (T) intermediates). Removed after a run
# when the run created them, so they do not clutter the student's folder.
_CWD_LITTER = ("timer.dat", "ijk.dat")

# Psi4 keeps one global state per process; serialize runs.
_RUN_LOCK = threading.Lock()


def is_psi4_available() -> bool:
    """True when Psi4 is importable in the current environment."""
    return _AVAILABLE


def _psi4_version() -> str:
    if not _AVAILABLE:
        return ""
    try:
        import importlib.metadata as im

        return im.version("psi4")
    except Exception:  # noqa: BLE001 — conda builds may ship no dist-info
        try:
            import psi4

            return str(getattr(psi4, "__version__", "unknown")).split("+")[0]
        except Exception:  # noqa: BLE001
            return "unknown"


def _d3_available() -> bool:
    """True when a Grimme D3 backend Psi4 can call is installed."""
    import shutil

    if importlib.util.find_spec("dftd3") is not None:
        return True
    return shutil.which("s-dftd3") is not None or shutil.which("dftd3") is not None


def supported_methods() -> Tuple[str, ...]:
    """QuantUI methods this Psi4 install can run (D3 ones need a backend)."""
    has_d3 = _d3_available()
    return tuple(m for m in _METHOD_MAP if has_d3 or m not in _D3_METHODS)


class Psi4Engine:
    """Psi4 adapter: single point, geometry optimization, frequencies."""

    @property
    def engine_id(self) -> str:
        return "psi4"

    def capabilities(self) -> EngineCapabilities:
        return EngineCapabilities(
            engine_id="psi4",
            display_name="Psi4",
            supported_calc_types=_CALC_TYPES,
            supported_methods=supported_methods(),
            supported_basis_sets=_PSI4_BASES,
            supports_solvent=False,
            supports_checkpoint_warm_start=False,
            supports_gpu=False,
            supports_post_hf=True,
            supports_orbital_export=True,
            platform_notes=(
                "Single points, geometry optimizations and frequencies with "
                "HF, DFT, MP2, CCSD and CCSD(T). Implicit solvent, GPU and "
                "checkpoints are not available with Psi4 yet. Install with "
                "conda install -c conda-forge psi4."
            ),
            version=_psi4_version(),
        )

    # ------------------------------------------------------------------ run
    def run(self, request: EngineRequest) -> EngineResult:
        self._validate_request(request)
        handler = {
            "single_point": self._run_single_point,
            "geometry_opt": self._run_geometry_opt,
            "frequency": self._run_frequency,
        }[request.calc_type]
        try:
            psi4 = _import_psi4()
        except (ImportError, OSError) as exc:
            raise EngineUnavailableError(
                f"Psi4 could not be imported: {exc}",
                user_message=(
                    "Psi4 is installed but could not start. Reinstall it with "
                    "conda install -c conda-forge psi4 and restart the kernel."
                ),
            ) from exc
        atoms, coordinates = _molecule_arrays(request.molecule)
        stream = request.progress_stream or sys.stdout
        with (
            _RUN_LOCK,
            _Psi4Session(psi4, request, stream) as session,
            redirect_stdout(stream),
        ):
            try:
                return handler(psi4, session, request, atoms, coordinates)
            except EngineUnavailableError:
                raise
            except Exception as exc:  # noqa: BLE001 — normalize Psi4 failures
                print(f"\nPsi4 failed: {type(exc).__name__}: {exc}", file=stream)
                return _error_result(request, atoms, exc, self.engine_id)

    # ---------------------------------------------------------- single point
    def _run_single_point(
        self,
        psi4: Any,
        session: _Psi4Session,
        request: EngineRequest,
        atoms: List[str],
        coordinates: List[List[float]],
    ) -> EngineResult:
        session.banner("single point")
        session.set_molecule(atoms, coordinates)
        name = _METHOD_MAP[request.method]
        energy, wfn = psi4.energy(name, return_wfn=True)
        native = _session_result(psi4, wfn, request, atoms, coordinates, energy)
        warnings = list(session.warnings)
        native.engine_id = self.engine_id
        return EngineResult(
            request_id=request.request_id,
            engine_id=self.engine_id,
            status="success",
            converged=bool(native.converged),
            energy_hartree=float(native.energy_hartree),
            n_iterations=int(native.n_iterations),
            method=request.method,
            basis=request.basis,
            formula=native.formula,
            homo_lumo_gap_ev=native.homo_lumo_gap_ev,
            warnings=warnings,
            native_result=native,
        )

    # --------------------------------------------------------- geometry opt
    def _run_geometry_opt(
        self,
        psi4: Any,
        session: _Psi4Session,
        request: EngineRequest,
        atoms: List[str],
        coordinates: List[List[float]],
    ) -> EngineResult:
        from quantui.molecule import Molecule
        from quantui.optimizer import OptimizationResult

        session.banner("geometry optimization (optking)")
        mol = session.set_molecule(atoms, coordinates)
        steps = _positive_int(request.options.get("steps"), default=200)
        opt_options: Dict[str, Any] = {"geom_maxiter": steps}
        frozen = [int(i) for i in request.options.get("frozen_atoms") or []]
        if frozen:
            opt_options["frozen_cartesian"] = " ".join(
                f"{i + 1} xyz" for i in sorted(set(frozen))
            )
        psi4.set_options(opt_options)
        name = _METHOD_MAP[request.method]
        converged = True
        try:
            energy, wfn, history = psi4.optimize(
                name, return_wfn=True, return_history=True, molecule=mol
            )
        except psi4.OptimizationConvergenceError as exc:
            converged = False
            wfn = exc.wfn
            energy = wfn.energy()
            history = {"energy": [], "coordinates": []}
            session.warnings.append(
                f"Psi4 optking did not converge within {steps} steps."
            )

        frames: List[Molecule] = []
        energies: List[float] = []

        def _frame(xyz_bohr: Any) -> Molecule:
            return Molecule(
                atoms=list(atoms),
                coordinates=[
                    [float(v) * _BOHR_TO_ANGSTROM for v in row]
                    for row in _as_rows(xyz_bohr)
                ],
                charge=request.charge,
                multiplicity=request.multiplicity,
            )

        for xyz, e in zip(
            history.get("coordinates") or [], history.get("energy") or []
        ):
            frames.append(_frame(_np(xyz)))
            energies.append(float(e))
        final_xyz = _np(wfn.molecule().geometry())
        final = _frame(final_xyz)
        if not frames:
            frames = [
                Molecule(
                    atoms=list(atoms),
                    coordinates=[list(map(float, c)) for c in coordinates],
                    charge=request.charge,
                    multiplicity=request.multiplicity,
                )
            ]
            energies = [float(energy)]
        frames.append(final)
        energies.append(float(energy))
        # optking's history repeats the converged geometry as its last entry.
        if len(frames) >= 2 and _same_geometry(frames[-2], frames[-1]):
            frames.pop(-2)
            energies.pop(-2)

        final_coords = final.coordinates
        wfn = _with_orbitals(psi4, name, wfn, wfn.molecule(), session)
        sp = _session_result(psi4, wfn, request, atoms, final_coords, energy)
        native = OptimizationResult(
            molecule=final,
            trajectory=frames,
            energies_hartree=energies,
            converged=converged and bool(sp.converged),
            n_steps=len(frames) - 1,
            method=request.method,
            basis=request.basis,
            formula=sp.formula,
            mo_energy_hartree=sp.mo_energy_hartree,
            mo_occ=sp.mo_occ,
            mo_coeff=sp.mo_coeff,
            pyscf_mol_atom=sp.pyscf_mol_atom,
            pyscf_mol_basis=sp.pyscf_mol_basis,
            density_fit=sp.density_fit,
            frozen_atoms=frozen,
            atom_symbols=sp.atom_symbols,
            mulliken_charges=sp.mulliken_charges,
            dipole_moment_debye=sp.dipole_moment_debye,
            dipole_vector_debye=sp.dipole_vector_debye,
            engine_id=self.engine_id,
        )
        return EngineResult(
            request_id=request.request_id,
            engine_id=self.engine_id,
            status="success",
            converged=native.converged,
            energy_hartree=native.energy_hartree,
            n_iterations=native.n_steps,
            method=request.method,
            basis=request.basis,
            formula=native.formula,
            homo_lumo_gap_ev=sp.homo_lumo_gap_ev,
            warnings=list(session.warnings),
            native_result=native,
        )

    # ------------------------------------------------------------ frequency
    def _run_frequency(
        self,
        psi4: Any,
        session: _Psi4Session,
        request: EngineRequest,
        atoms: List[str],
        coordinates: List[List[float]],
    ) -> EngineResult:
        from quantui.freq_calc import FreqResult

        session.banner("harmonic frequencies")
        mol = session.set_molecule(atoms, coordinates)
        name = _METHOD_MAP[request.method]
        # Project translations and rotations even off a stationary point, as
        # PySCF's harmonic analysis does; Psi4 would otherwise keep the
        # rotations as (spurious) vibrations there.
        energy, wfn = psi4.frequency(
            name,
            return_wfn=True,
            molecule=mol,
            project_trans=True,
            project_rot=True,
        )
        vib = wfn.frequency_analysis or {}
        wfn = _with_orbitals(psi4, name, wfn, mol, session)
        sp = _session_result(psi4, wfn, request, atoms, coordinates, energy)
        freqs, intensities, modes = _vibrations(vib, len(atoms))
        if not freqs:
            session.warnings.append("Psi4 returned no vibrational modes.")
        thermo = None
        zpve = 0.5 * sum(f for f in freqs if f > 0) / 219474.6313632
        try:
            from quantui.freq_calc import compute_thermochemistry

            thermo = compute_thermochemistry(
                list(atoms),
                [list(map(float, c)) for c in coordinates],
                energy_hartree=float(energy),
                frequencies_cm1=freqs,
                charge=request.charge,
                multiplicity=request.multiplicity,
            )
            zpve = thermo.zpve_hartree
        except Exception as exc:  # noqa: BLE001 — thermo needs PySCF; additive
            session.warnings.append(f"Thermochemistry unavailable: {exc}")
        native = FreqResult(
            energy_hartree=float(energy),
            homo_lumo_gap_ev=sp.homo_lumo_gap_ev,
            converged=bool(sp.converged) and bool(freqs),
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
            mo_coeff=sp.mo_coeff,
            pyscf_mol_atom=sp.pyscf_mol_atom,
            pyscf_mol_basis=sp.pyscf_mol_basis,
            atom_symbols=sp.atom_symbols,
            mulliken_charges=sp.mulliken_charges,
            dipole_moment_debye=sp.dipole_moment_debye,
            dipole_vector_debye=sp.dipole_vector_debye,
            spin_square=sp.spin_square,
            density_fit=sp.density_fit,
            scf_variant=sp.scf_variant,
        )
        native.engine_id = self.engine_id  # type: ignore[attr-defined]
        return EngineResult(
            request_id=request.request_id,
            engine_id=self.engine_id,
            status="success",
            converged=native.converged,
            energy_hartree=native.energy_hartree,
            n_iterations=native.n_iterations,
            method=request.method,
            basis=request.basis,
            formula=native.formula,
            homo_lumo_gap_ev=native.homo_lumo_gap_ev,
            warnings=list(session.warnings),
            native_result=native,
        )

    # ------------------------------------------------------------ validate
    def _validate_request(self, request: EngineRequest) -> None:
        if request.calc_type not in _CALC_TYPES:
            raise UnsupportedCapabilityError(
                f"Psi4 does not support {request.calc_type!r} yet.",
                user_message=(
                    "Psi4 supports Single Point, Geometry Opt and Frequency "
                    "calculations. Select PySCF for the other types."
                ),
            )
        if request.method not in _METHOD_MAP:
            raise UnsupportedCapabilityError(
                f"Psi4 method {request.method!r} is not mapped.",
                user_message=f"{request.method} is not available with Psi4.",
            )
        if request.method in _D3_METHODS and not _d3_available():
            raise UnsupportedCapabilityError(
                "No D3 dispersion backend for Psi4.",
                user_message=(
                    f"{request.method} needs Grimme's D3 correction. Install "
                    "it with conda install -c conda-forge dftd3-python."
                ),
            )
        if request.basis not in _PSI4_BASES:
            raise UnsupportedCapabilityError(
                f"Psi4 basis {request.basis!r} is not enabled.",
                user_message=f"{request.basis} is not available with Psi4.",
            )
        if request.solvent:
            raise UnsupportedCapabilityError(
                "Psi4 solvent models are not enabled.",
                user_message="Implicit solvent is not available with Psi4 yet.",
            )
        if request.method == "RHF" and request.multiplicity != 1:
            # Psi4 runs ROHF here (as PySCF's RHF factory does); fine.
            pass
        _molecule_arrays(request.molecule)


# ============================================================================
# Psi4 session: options, molecule, live log
# ============================================================================


class _Psi4Session:
    """Set up Psi4 for one request and stream its output file live."""

    def __init__(self, psi4: Any, request: EngineRequest, stream: IO[str]) -> None:
        self.psi4 = psi4
        self.request = request
        self.stream = stream
        self.warnings: List[str] = []
        self.density_fit = False
        self.threads = 1
        self.memory_mb = 2000
        self._tmpdir: Optional[tempfile.TemporaryDirectory] = None
        self._tail: Optional[_LogTail] = None
        self._litter_before: set = set()

    def __enter__(self) -> _Psi4Session:
        # A cancel requested before this stage starts (for example during the
        # optimization before a Frequency run) must not start it.
        raise_if_cancelled(cancel_check_from_stream(self.stream))
        psi4 = self.psi4
        req = self.request
        self._litter_before = {f for f in _CWD_LITTER if os.path.exists(f)}
        self._tmpdir = tempfile.TemporaryDirectory(prefix="quantui-psi4-")
        out = os.path.join(self._tmpdir.name, "psi4.out")
        psi4.core.clean()
        psi4.core.clean_options()
        psi4.core.clean_variables()
        psi4.set_output_file(out, False)
        psi4.core.IOManager.shared_object().set_default_path(self._tmpdir.name)
        self.threads = _positive_int(
            req.options.get("ncores"), default=_default_threads()
        )
        self.memory_mb = _positive_int(req.options.get("memory_mb"), default=2000)
        psi4.core.set_num_threads(self.threads)
        psi4.set_memory(f"{self.memory_mb} MB")
        self.density_fit = _density_fit(req)
        options: Dict[str, Any] = {
            "basis": req.basis,
            "puream": True,
            "reference": _reference(req.method, req.multiplicity),
            "scf_type": "df" if self.density_fit else "pk",
            "mp2_type": "conv",
            "cc_type": "conv",
            "e_convergence": _positive_float(
                req.options.get("conv_crit"), default=1.0e-8
            ),
            "d_convergence": 1.0e-8,
            "maxiter": _positive_int(req.options.get("max_iterations"), default=100),
            "fail_on_maxiter": True,
        }
        psi4.set_options(options)
        self._tail = _LogTail(out, self.stream)
        self._tail.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        cancelled = False
        try:
            if self._tail is not None:
                self._tail.stop()
                cancelled = self._tail.cancelled and exc[0] is None
        finally:
            try:
                self.psi4.core.close_outfile()
            except Exception:  # noqa: BLE001
                pass
            try:
                self.psi4.core.clean()
            except Exception:  # noqa: BLE001
                pass
            if self._tmpdir is not None:
                self._tmpdir.cleanup()
            for name in _CWD_LITTER:
                if name not in self._litter_before:
                    try:
                        os.remove(name)
                    except OSError:
                        pass
        if cancelled:
            # Cancel was requested while Psi4 was working: stop here, in the
            # run thread, rather than carry on to the next stage.
            raise CalcCancelled()

    def banner(self, what: str) -> None:
        req = self.request
        print(
            "\n-- Psi4 " + what + " " + "-" * max(4, 50 - len(what)),
            file=self.stream,
        )
        print(
            f"Engine: Psi4 {_psi4_version() or 'unknown'} | "
            f"{req.method}/{req.basis} | reference "
            f"{_reference(req.method, req.multiplicity).upper()} | "
            f"density fitting: {'on' if self.density_fit else 'off'} | "
            f"{self.threads} thread{'' if self.threads == 1 else 's'}, "
            f"{self.memory_mb} MB",
            file=self.stream,
        )
        _flush(self.stream)

    def set_molecule(self, atoms: List[str], coordinates: List[List[float]]) -> Any:
        req = self.request
        lines = [f"{int(req.charge)} {int(req.multiplicity)}"]
        for sym, (x, y, z) in zip(atoms, coordinates):
            lines.append(f"{sym} {float(x):.10f} {float(y):.10f} {float(z):.10f}")
        lines += ["units angstrom", "symmetry c1", "no_com", "no_reorient"]
        return self.psi4.geometry("\n".join(lines))


class _LogTail(threading.Thread):
    """Copy new text from Psi4's output file to ``stream`` as it appears.

    It also notices Cancel. The app cancels by raising
    :class:`CalcCancelled` from the log stream's ``write``; PySCF writes to
    that stream from the run thread, so the exception lands in the
    calculation. Psi4 writes to a file and *this* thread copies it over, so
    the exception lands here instead. Psi4 cannot be stopped part-way from
    inside the process (raising in the run thread while it is inside Psi4
    left Psi4 unusable for the next run in tests), so the tail records the
    request in ``cancelled`` and the session raises :class:`CalcCancelled`
    in the run thread as soon as the current Psi4 call returns.
    """

    def __init__(self, path: str, stream: IO[str]) -> None:
        super().__init__(daemon=True)
        self.path = path
        self.stream = stream
        self._stop_evt = threading.Event()
        self._pos = 0
        self._cancel_check = cancel_check_from_stream(stream)
        #: True once the stream reported a cancel request.
        self.cancelled = False

    def _pump(self) -> None:
        try:
            with open(self.path, encoding="utf-8", errors="replace") as fh:
                fh.seek(self._pos)
                text = fh.read()
                self._pos = fh.tell()
        except OSError:
            return
        if text and not self.cancelled:
            try:
                self.stream.write(text)
                _flush(self.stream)
            except CalcCancelled:
                self.cancelled = True
            except Exception:  # noqa: BLE001 — a closed widget must not kill runs
                pass

    def _poll_cancel(self) -> None:
        if self.cancelled or self._cancel_check is None:
            return
        try:
            self.cancelled = bool(self._cancel_check())
        except Exception:  # noqa: BLE001
            pass

    def run(self) -> None:
        while not self._stop_evt.is_set():
            self._pump()
            self._poll_cancel()
            time.sleep(0.25)

    def stop(self) -> None:
        self._stop_evt.set()
        self.join(timeout=2.0)
        self._pump()
        self._poll_cancel()


# ============================================================================
# Result extraction
# ============================================================================


def _session_result(
    psi4: Any,
    wfn: Any,
    request: EngineRequest,
    atoms: List[str],
    coordinates: List[List[float]],
    energy: float,
) -> Any:
    """Build a :class:`SessionResult` from a Psi4 wavefunction."""
    import numpy as np

    from quantui.session_calc import SessionResult

    method = request.method
    ref_wfn = getattr(wfn, "reference_wavefunction", lambda: None)() or wfn
    nalpha, nbeta = int(ref_wfn.nalpha()), int(ref_wfn.nbeta())
    reference = _reference(method, request.multiplicity)
    unrestricted = reference in ("uhf", "uks")
    eps_a = np.asarray(ref_wfn.epsilon_a().np, dtype=float).ravel()
    eps_b = np.asarray(ref_wfn.epsilon_b().np, dtype=float).ravel()
    occ_a = np.zeros_like(eps_a)
    occ_a[:nalpha] = 1.0
    occ_b = np.zeros_like(eps_b)
    occ_b[:nbeta] = 1.0
    if unrestricted:
        mo_energy: Any = np.vstack([eps_a, eps_b])
        mo_occ: Any = np.vstack([occ_a, occ_b])
    else:
        mo_energy = eps_a
        mo_occ = occ_a + occ_b

    def _var(name: str) -> Optional[float]:
        try:
            if psi4.core.has_scalar_variable(name):
                return float(psi4.core.scalar_variable(name))
        except Exception:  # noqa: BLE001
            pass
        return None

    iters = _var("SCF ITERATIONS")
    result = SessionResult(
        energy_hartree=float(energy),
        homo_lumo_gap_ev=_gap_ev(mo_energy, mo_occ),
        converged=True,
        n_iterations=int(iters) if iters is not None else -1,
        method=method,
        basis=request.basis,
        formula=_formula(atoms),
        density_fit=bool(_density_fit(request)),
        scf_variant=reference.upper(),
        engine_id="psi4",
    )
    result.mo_energy_hartree = mo_energy
    result.mo_occ = mo_occ
    result.atom_symbols = list(atoms)
    result.pyscf_mol_atom = [
        (s, [float(x), float(y), float(z)]) for s, (x, y, z) in zip(atoms, coordinates)
    ]
    result.pyscf_mol_basis = request.basis
    if hasattr(result, "multiplicity"):
        result.multiplicity = request.multiplicity
    if method in _D3_METHODS:
        result.dispersion_applied = True
    if method == "MP2":
        result.mp2_correlation_hartree = _var("MP2 CORRELATION ENERGY")
    if method in ("CCSD", "CCSD(T)"):
        result.ccsd_correlation_hartree = _var("CCSD CORRELATION ENERGY")
        result.cc_converged = True
    if method == "CCSD(T)":
        result.ccsd_t_correction_hartree = _var("(T) CORRECTION ENERGY")
    if unrestricted or request.multiplicity != 1:
        result.spin_square = _spin_square(ref_wfn, nalpha, nbeta, unrestricted)

    # Mulliken charges and the dipole of the SCF density.
    try:
        psi4.oeprop(ref_wfn, "MULLIKEN_CHARGES", "DIPOLE", title="QUANTUI")
        charges = np.asarray(ref_wfn.atomic_point_charges().np, dtype=float)
        result.mulliken_charges = [float(q) for q in charges]
        dip = np.asarray(ref_wfn.variable("QUANTUI DIPOLE"), dtype=float).ravel()
        dip_debye = dip * _AU_TO_DEBYE
        result.dipole_vector_debye = [float(v) for v in dip_debye]
        result.dipole_moment_debye = float(np.linalg.norm(dip_debye))
    except Exception:  # noqa: BLE001 — properties are additive
        pass

    # MO coefficients in PySCF AO order, for the isosurface panel.
    try:
        result.mo_coeff = _pyscf_mo_coeff(
            psi4, ref_wfn, unrestricted, request, result.pyscf_mol_atom
        )
    except Exception:  # noqa: BLE001 — additive; panel shows "unavailable"
        result.mo_coeff = None
    return result


def _pyscf_mo_coeff(
    psi4: Any, wfn: Any, unrestricted: bool, request: EngineRequest, atom_spec: Any
) -> Any:
    """Psi4 MO coefficients in the AO basis PySCF builds for the same input.

    Psi4 and PySCF order basis functions differently (Psi4 keeps the basis
    file's shell order and m = 0, +1, -1, ... for spherical functions; PySCF
    groups shells by l and orders m = -l .. +l). The orbitals go through a
    Molden file, which PySCF reads into a molecule of its own, and are then
    projected onto ``gto.M(atom, basis)`` — the molecule QuantUI's orbital
    panels rebuild from ``pyscf_mol_atom`` / ``pyscf_mol_basis`` — with the
    cross overlap: C = S⁻¹ S_cross C_molden. Both bases span the same space,
    so the projection is exact; it is checked by orthonormality.
    """
    import numpy as np
    from pyscf import gto
    from pyscf.tools import molden as pyscf_molden

    with tempfile.TemporaryDirectory(prefix="quantui-psi4-molden-") as tmp:
        path = os.path.join(tmp, "orbitals.molden")
        psi4.molden(wfn, path)
        mol_m, _energy, coeff, _occ, _irrep, _spin = pyscf_molden.load(path)
    mol = gto.M(
        atom=atom_spec,
        basis=request.basis,
        charge=int(request.charge),
        spin=int(request.multiplicity) - 1,
        verbose=0,
    )
    s = mol.intor("int1e_ovlp")
    proj = np.linalg.solve(s, gto.intor_cross("int1e_ovlp", mol, mol_m))

    def _one(c: Any) -> Any:
        out = proj @ np.asarray(c, dtype=float)
        err = np.abs(out.T @ s @ out - np.eye(out.shape[1])).max()
        if err > 1.0e-6:
            raise ValueError(f"MO projection not orthonormal ({err:.1e})")
        return out

    if isinstance(coeff, tuple) or np.ndim(coeff) == 3:
        both = np.asarray([_one(c) for c in coeff])
        return both if unrestricted else both[0]
    return _one(coeff)


def _vibrations(
    vib: Dict[str, Any], n_atoms: int
) -> Tuple[List[float], List[float], Optional[List[Any]]]:
    """Frequencies (cm⁻¹, imaginary negative), IR intensities and modes."""
    import numpy as np

    def _data(key: str) -> Any:
        item = vib.get(key)
        return None if item is None else getattr(item, "data", item)

    omega = _data("omega")
    labels = _data("TRV")
    if omega is None:
        return [], [], None
    omega = np.asarray(omega)
    keep = [
        i
        for i in range(len(omega))
        if (labels is None or str(labels[i]).startswith("V"))
    ]
    freqs: List[float] = []
    for i in keep:
        w = omega[i]
        if abs(np.imag(w)) > abs(np.real(w)):
            freqs.append(-float(abs(np.imag(w))))
        else:
            freqs.append(float(np.real(w)))
    ir = _data("IR_intensity")
    intensities = [float(np.real(ir[i])) for i in keep] if ir is not None else []
    modes = None
    x = _data("x")
    if x is not None:
        x = np.asarray(np.real(x), dtype=float)
        modes = []
        for i in keep:
            v = x[:, i].reshape(n_atoms, 3)
            norm = np.linalg.norm(v)
            modes.append((v / norm if norm > 0 else v).tolist())
    return freqs, intensities, modes


def _spin_square(wfn: Any, nalpha: int, nbeta: int, unrestricted: bool) -> float:
    """⟨S²⟩ of a UHF/UKS determinant; the exact value for ROHF."""
    sz = 0.5 * (nalpha - nbeta)
    exact = sz * (sz + 1.0)
    if not unrestricted:
        return exact
    import numpy as np

    ca = np.asarray(wfn.Ca_subset("AO", "OCC").np)
    cb = np.asarray(wfn.Cb_subset("AO", "OCC").np)
    import psi4

    mints = psi4.core.MintsHelper(wfn.basisset())
    s = np.asarray(mints.ao_overlap().np)
    overlap = ca.T @ s @ cb
    return float(exact + nbeta - np.sum(overlap**2))


def _gap_ev(mo_energy: Any, mo_occ: Any) -> Optional[float]:
    """Frontier HOMO-LUMO gap (eV), by the same rule as the PySCF path.

    *mo_energy* / *mo_occ* are the arrays saved with the result: 2-D for
    UHF/UKS (the gap spans both spin channels), 1-D for RHF/RKS and ROHF.
    ROHF has one orbital set, so its LUMO is the first orbital with no
    electron at all; reading it per spin channel would take the singly
    occupied orbital as the beta LUMO and give a zero gap.
    """
    from quantui.session_calc import homo_lumo_gap_hartree

    try:
        gap = homo_lumo_gap_hartree(mo_energy, mo_occ)
    except (IndexError, ValueError, TypeError):
        return None
    return None if gap is None else float(gap) * _HARTREE_TO_EV


# ============================================================================
# Helpers
# ============================================================================


def _has_orbitals(wfn: Any) -> bool:
    try:
        ref = getattr(wfn, "reference_wavefunction", lambda: None)() or wfn
        return ref.epsilon_a() is not None
    except Exception:  # noqa: BLE001
        return False


def _with_orbitals(psi4: Any, name: str, wfn: Any, mol: Any, session: Any) -> Any:
    """``wfn`` if it carries orbitals, else a single point at its geometry.

    Finite-difference Hessians (DFT, post-HF) and some gradient paths return
    a wavefunction without orbitals; the result card, orbital and population
    panels need them, so one extra single point supplies them.
    """
    if _has_orbitals(wfn):
        return wfn
    print(
        "\nPsi4 returned no orbitals for this step (finite-difference "
        "derivatives); running a single point at the same geometry for the "
        "orbital and population analysis.",
        file=session.stream,
    )
    _energy, sp_wfn = psi4.energy(name, return_wfn=True, molecule=mol)
    return sp_wfn


def _import_psi4() -> Any:
    import psi4

    return psi4


def _reference(method: str, multiplicity: int) -> str:
    """Psi4 ``reference`` for a QuantUI method and multiplicity."""
    open_shell = int(multiplicity) != 1
    if method == "UHF":
        return "uhf"
    if method == "RHF" or method in _POST_HF:
        return "rohf" if open_shell else "rhf"
    # DFT
    return "uks" if open_shell else "rks"


def _density_fit(request: EngineRequest) -> bool:
    """Whether this run uses density-fitted SCF integrals.

    Never for MP2 / CCSD / CCSD(T), as on the PySCF path: fitting their HF
    reference changes the correlation energy, and the result would not be
    labelled as fitted.
    """
    if request.method in _POST_HF:
        return False
    value = request.options.get("density_fit")
    if value is not None:
        return bool(value)
    try:
        from quantui.density_fitting import _density_fit_enabled_in_settings

        return bool(_density_fit_enabled_in_settings())
    except Exception:  # noqa: BLE001
        return False


def _error_result(
    request: EngineRequest, atoms: List[str], exc: BaseException, engine_id: str
) -> EngineResult:
    name = type(exc).__name__
    if "Convergence" in name:
        user = (
            "Psi4 could not converge this calculation. Review the live output; "
            "a smaller basis, a different method or a better starting geometry "
            "may help."
        )
    else:
        user = (
            "Psi4 could not complete this calculation. Review the live output "
            "for its diagnostic details."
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
            "code": "PSI4_CALCULATION_FAILED",
            "message": f"{name}: {exc}",
            "user_message": user,
            "retryable": False,
        },
    )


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


def _np(matrix: Any) -> Any:
    import numpy as np

    return np.asarray(getattr(matrix, "np", matrix), dtype=float)


def _as_rows(xyz: Any) -> Any:
    return _np(xyz).reshape(-1, 3).tolist()


def _same_geometry(a: Any, b: Any, tol: float = 1.0e-6) -> bool:
    return all(
        abs(p - q) < tol
        for ca, cb in zip(a.coordinates, b.coordinates)
        for p, q in zip(ca, cb)
    )


def _flush(stream: IO[str]) -> None:
    flush = getattr(stream, "flush", None)
    if callable(flush):
        try:
            flush()
        except Exception:  # noqa: BLE001
            pass


def _default_threads() -> int:
    """Threads for a run whose request names none (``options["ncores"]``).

    What PySCF would use in this process (``OMP_NUM_THREADS``, else every
    core it sees), capped at the cores this session may use (a SLURM
    allocation or CPU affinity), so the two engines run, and are timed, on
    the same footing. Psi4's own default is a single thread.
    """
    try:
        from quantui.freq_ir_workers import available_cpu_count

        cores = max(1, int(available_cpu_count()))
    except Exception:  # noqa: BLE001 — never fail a run over a thread count
        return 1
    try:
        from quantui.calc_log import current_thread_count

        pyscf_threads = current_thread_count()
    except Exception:  # noqa: BLE001
        pyscf_threads = None
    if pyscf_threads and pyscf_threads > 0:
        return min(int(pyscf_threads), cores)
    return cores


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


def build_psi4_engine() -> Optional[QuantumEngine]:
    if not _AVAILABLE:
        return None
    return Psi4Engine()
