"""Quantum ESPRESSO adapter: periodic plane-wave DFT through pw.x.

Unlike PySCF and PyFock this engine works on crystals: the request's
``molecule`` dict carries ``cell`` (3×3, Å) and ``pbc`` besides ``atoms`` and
``coords`` (see :meth:`quantui.periodic.Crystal.to_dict`). The ``basis`` field
names the pseudopotential family (``SSSP-efficiency``); the plane-wave cutoffs
come from that family unless the options override them.

pw.x is an external program, so availability is a PATH probe, not an import:
``conda install -c conda-forge qe sssp`` provides both pw.x and the
pseudopotentials.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional

from .base import (
    EngineCapabilities,
    EngineError,
    EngineRequest,
    EngineResult,
    EngineUnavailableError,
    UnsupportedCapabilityError,
)

QE_ENGINE_ID = "qe"
QE_CALC_TYPES = ("single_point", "band_structure", "dos", "bands_dos")
QE_METHODS = ("PBE",)
QE_PSEUDO_FAMILIES = ("SSSP-efficiency",)

# Run options the adapter passes through to quantui.periodic.run_qe.
_PASSTHROUGH_OPTIONS = (
    "workdir",
    "mpi_procs",
    "pseudo_dir",
    "ecutwfc",
    "ecutrho",
    "kgrid",
    "kspacing",
    "dos_kgrid",
    "dos_kspacing",
    "band_npoints",
    "occupations",
    "degauss_ry",
    "spin_polarized",
    "conv_thr",
    "dos_sigma_ev",
    "timeout_s",
    "keep_scratch",
)


class QEExecutionError(EngineError):
    code = "EXECUTION_FAILED"


class QEValidationError(EngineError):
    code = "VALIDATION_ERROR"


def is_qe_available() -> bool:
    """True when a pw.x executable can be found (PATH or $QUANTUI_PW_COMMAND)."""
    from quantui.periodic.workflow import pw_command

    return pw_command() is not None


def _drop_scratch(opts: Dict[str, Any]) -> None:
    """Remove ``<workdir>/tmp`` unless the caller asked to keep scratch."""
    workdir = opts.get("workdir")
    if not workdir or opts.get("keep_scratch", True):
        return
    import shutil
    from pathlib import Path

    shutil.rmtree(Path(str(workdir)) / "tmp", ignore_errors=True)


class QEEngine:
    """Periodic plane-wave DFT (SCF, band structure, DOS) with pw.x."""

    @property
    def engine_id(self) -> str:
        return QE_ENGINE_ID

    def capabilities(self) -> EngineCapabilities:
        return EngineCapabilities(
            engine_id=QE_ENGINE_ID,
            display_name="Quantum ESPRESSO",
            supported_calc_types=QE_CALC_TYPES,
            supported_methods=QE_METHODS,
            supported_basis_sets=QE_PSEUDO_FAMILIES,
            supports_solvent=False,
            supports_checkpoint_warm_start=False,
            supports_gpu=False,
            supports_post_hf=False,
            supports_orbital_export=False,
            platform_notes=(
                "Periodic crystals only (needs a unit cell): PBE with SSSP "
                "efficiency pseudopotentials; SCF energy, band structure along "
                "the standard high-symmetry path, and density of states. "
                "Install with 'conda install -c conda-forge qe sssp' "
                "(Linux/macOS/WSL)."
            ),
            version="",
        )

    def run(self, request: EngineRequest) -> EngineResult:
        from quantui.periodic import Crystal, CrystalError, PseudoError, run_qe
        from quantui.periodic.workflow import PwRunError

        self._validate(request)
        try:
            crystal = Crystal.from_dict(request.molecule)
        except CrystalError as exc:
            raise QEValidationError(str(exc), user_message=str(exc)) from exc
        opts: Dict[str, Any] = {
            k: request.options[k] for k in _PASSTHROUGH_OPTIONS if k in request.options
        }
        if request.multiplicity > 1 and "spin_polarized" not in opts:
            opts["spin_polarized"] = True
        try:
            result = run_qe(
                crystal,
                request.calc_type,
                method=request.method.upper(),
                pw_command_line=request.options.get("pw_command"),
                stream=request.progress_stream,
                **opts,
            )
        except BaseException as exc:
            # A stopped or failed run never reaches run_qe's own cleanup:
            # drop pw.x's scratch (wavefunctions, charge density) here.
            _drop_scratch(opts)
            if isinstance(exc, PwRunError):
                if "not installed" in exc.user_message:
                    raise EngineUnavailableError(
                        str(exc), user_message=exc.user_message
                    ) from exc
                raise QEExecutionError(str(exc), user_message=exc.user_message) from exc
            if isinstance(exc, PseudoError):
                raise EngineUnavailableError(str(exc), user_message=str(exc)) from exc
            raise
        return EngineResult(
            request_id=request.request_id,
            engine_id=QE_ENGINE_ID,
            status="success",
            converged=result.converged,
            energy_hartree=result.energy_hartree,
            n_iterations=result.n_scf_steps,
            method=result.method,
            basis=result.pseudo_family,
            formula=result.formula,
            homo_lumo_gap_ev=result.gap_ev,
            warnings=list(result.warnings),
            native_result=result,
        )

    @staticmethod
    def _validate(request: EngineRequest) -> None:
        if request.calc_type not in QE_CALC_TYPES:
            raise UnsupportedCapabilityError(
                f"Quantum ESPRESSO does not support {request.calc_type!r}.",
                user_message=(
                    "Quantum ESPRESSO runs SCF, band structure and DOS "
                    "calculations on crystals in this version."
                ),
            )
        if request.method.upper() not in QE_METHODS:
            raise UnsupportedCapabilityError(
                f"Quantum ESPRESSO adapter does not support {request.method!r}.",
                user_message=(
                    "Only PBE is available with Quantum ESPRESSO, matching the "
                    "SSSP PBE pseudopotentials."
                ),
            )
        if request.charge != 0:
            raise UnsupportedCapabilityError(
                "Charged cells are not supported.",
                user_message=(
                    "Charged unit cells need a compensating background and are "
                    "not supported yet; use a neutral cell."
                ),
            )
        if request.solvent:
            raise UnsupportedCapabilityError(
                "Solvent is not supported for periodic calculations.",
                user_message="Implicit solvent is not available for crystals.",
            )
        if "cell" not in (request.molecule or {}):
            raise QEValidationError(
                "Quantum ESPRESSO needs a unit cell.",
                user_message=(
                    "Quantum ESPRESSO runs periodic crystals. Load a CIF or "
                    "POSCAR file or choose a crystal from the library."
                ),
            )


def build_qe_engine() -> Optional[QEEngine]:
    """The engine when pw.x is installed, else ``None``.

    ``QUANTUI_DISABLE_QE=1`` hides it (tests, or a site that does not want it
    offered).
    """
    if os.environ.get("QUANTUI_DISABLE_QE"):
        return None
    return QEEngine() if is_qe_available() else None
