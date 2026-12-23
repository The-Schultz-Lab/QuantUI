"""Quantum chemistry engine registry and normalized dispatch seam."""

from __future__ import annotations

import dataclasses
import sys
from typing import Iterable, Literal, Optional

from .base import (
    CALC_TYPES,
    EngineCapabilities,
    EngineError,
    EngineRequest,
    EngineResult,
    EngineUnavailableError,
    QuantumEngine,
    UnsupportedCapabilityError,
)
from .psi4_engine import Psi4Engine, build_psi4_engine, is_psi4_available
from .pyfock_engine import PyfockEngine, build_pyfock_engine, is_pyfock_available
from .pyscf_engine import PyscfEngine, build_pyscf_engine, is_pyscf_available
from .qe_engine import QEEngine, build_qe_engine, is_qe_available
from .xtb_engine import XtbEngine, build_xtb_engine, is_xtb_available

EnginePreference = Literal["auto", "pyscf", "pyfock", "psi4", "xtb"]
VALID_ENGINE_PREFERENCES: tuple[str, ...] = (
    "auto",
    "pyscf",
    "pyfock",
    "psi4",
    "xtb",
)
#: Molecular engines that run Geometry Opt and Frequency themselves through
#: the engine seam (the app otherwise calls PySCF directly for those).
SEAM_ENGINE_IDS: tuple[str, ...] = ("psi4", "xtb")
#: Engines that run periodic crystals rather than molecules. They are not a
#: molecular engine preference (``auto`` never resolves to one); a crystal
#: calculation asks for one with :func:`resolve_periodic_engine`.
PERIODIC_ENGINE_IDS: tuple[str, ...] = ("qe",)
DEFAULT_ENGINE_PREFERENCE: EnginePreference = "auto"


def _installed_engines() -> list[QuantumEngine]:
    engines: list[QuantumEngine] = []
    pyscf = build_pyscf_engine()
    if pyscf is not None:
        engines.append(pyscf)
    pyfock = build_pyfock_engine()
    if pyfock is not None:
        engines.append(pyfock)
    # Psi4 is offered by explicit choice only; ``auto`` never picks it.
    psi4 = build_psi4_engine()
    if psi4 is not None:
        engines.append(psi4)
    # xTB (tblite) is semiempirical: explicit choice only, like Psi4.
    xtb = build_xtb_engine()
    if xtb is not None:
        engines.append(xtb)
    qe = build_qe_engine()
    if qe is not None:
        engines.append(qe)
    return engines


def list_engines() -> list[EngineCapabilities]:
    """Return capability handshakes for every engine installed in this kernel."""
    return [engine.capabilities() for engine in _installed_engines()]


def _molecular(engines: list[QuantumEngine]) -> list[QuantumEngine]:
    return [e for e in engines if e.engine_id not in PERIODIC_ENGINE_IDS]


def resolve_periodic_engine(engine_id: str = "qe") -> QuantumEngine:
    """The installed periodic (crystal) engine *engine_id*."""
    for engine in _installed_engines():
        if engine.engine_id == engine_id and engine_id in PERIODIC_ENGINE_IDS:
            return engine
    raise EngineUnavailableError(
        f"Periodic engine {engine_id!r} is not installed.",
        user_message=(
            "Quantum ESPRESSO (pw.x) was not found. Install it with "
            "'conda install -c conda-forge qe sssp', or set QUANTUI_PW_COMMAND "
            "to the pw.x command."
        ),
    )


def _select_auto(engines: list[QuantumEngine]) -> QuantumEngine:
    by_id = {engine.engine_id: engine for engine in engines}
    if "pyscf" in by_id:
        return by_id["pyscf"]
    if "pyfock" in by_id:
        return by_id["pyfock"]
    raise EngineUnavailableError(
        "No quantum chemistry engine is installed.",
        user_message=(
            "QuantUI needs PySCF (Linux/macOS/WSL) or PyFock "
            "(pip install quantui[pyfock]) to run calculations."
        ),
    )


def _select_windows_auto(engines: list[QuantumEngine]) -> QuantumEngine:
    """Windows-native bootstrap: PyFock when PySCF is absent."""
    by_id = {engine.engine_id: engine for engine in engines}
    if sys.platform == "win32" and "pyscf" not in by_id and "pyfock" in by_id:
        return by_id["pyfock"]
    return _select_auto(engines)


def resolve_engine(preferred: EnginePreference | None = None) -> QuantumEngine:
    """Pick an engine by user preference or the v0.1 default policy.

    Resolution order:
    1. Explicit ``preferred`` of ``pyscf``, ``pyfock``, ``psi4`` or ``xtb``
       when that engine is installed.
    2. ``auto`` (or ``None``): PySCF when both are installed; PyFock-only on
       native Windows when PySCF is missing; otherwise the sole installed engine.
       Psi4 and xTB are never an ``auto`` choice.
    """
    engines = _molecular(_installed_engines())
    choice = preferred or DEFAULT_ENGINE_PREFERENCE

    if choice == "auto":
        return _select_windows_auto(engines)

    by_id = {engine.engine_id: engine for engine in engines}
    if choice not in by_id:
        installed = ", ".join(sorted(by_id)) or "none"
        raise EngineUnavailableError(
            f"Engine {choice!r} is not installed (found: {installed}).",
            user_message=(
                f"The {choice} engine is not available in this environment. "
                "Check the System Settings tab for install guidance."
            ),
        )
    return by_id[choice]


def _match_basis(requested: str, supported: Iterable[str]) -> Optional[str]:
    """Return the engine's own spelling of ``requested``, or ``None``.

    Basis names are case-insensitive (``sto-3g`` is ``STO-3G``) and the two
    Pople notations name the same set (``6-31G(d)`` is ``6-31G*``), so the
    match ignores case and accepts either notation. The engine's listed
    spelling is returned so adapters that compare exactly still accept it.
    """
    from quantui.config import pople_notation_alias

    wanted = str(requested).strip().upper()
    for name in supported:
        if wanted in (name.upper(), pople_notation_alias(name).upper()):
            return name
    return None


def run_calc(
    request: EngineRequest,
    preferred: EnginePreference | None = None,
) -> EngineResult:
    """Resolve an engine, validate its handshake, and run one request.

    A request whose structure carries a unit cell (``molecule["cell"]``) goes
    to the periodic engine; *preferred* only chooses among molecular engines.
    """
    if (request.molecule or {}).get("cell") is not None:
        engine = resolve_periodic_engine()
    else:
        engine = resolve_engine(preferred)
    caps = engine.capabilities()
    if request.calc_type not in caps.supported_calc_types:
        raise UnsupportedCapabilityError(
            f"{caps.display_name} does not support {request.calc_type!r}.",
            user_message=(
                f"{caps.display_name} does not support this calculation type. "
                "Choose a supported type or select another engine."
            ),
        )
    if request.method.upper() not in {m.upper() for m in caps.supported_methods}:
        raise UnsupportedCapabilityError(
            f"{caps.display_name} does not support method {request.method!r}.",
            user_message=(
                f"{request.method} is not available with {caps.display_name}. "
                "Choose one of the methods shown in the engine-gated menu."
            ),
        )
    if caps.supported_basis_sets is not None:
        basis = _match_basis(request.basis, caps.supported_basis_sets)
        if basis is None:
            raise UnsupportedCapabilityError(
                f"{caps.display_name} does not support basis {request.basis!r}.",
                user_message=(
                    f"{request.basis} is not available with {caps.display_name}. "
                    "Choose one of the basis sets shown in the engine-gated menu."
                ),
            )
        if basis != request.basis:
            request = dataclasses.replace(request, basis=basis)
    return engine.run(request)


__all__ = [
    "CALC_TYPES",
    "DEFAULT_ENGINE_PREFERENCE",
    "EngineCapabilities",
    "EngineError",
    "EnginePreference",
    "EngineRequest",
    "EngineResult",
    "EngineUnavailableError",
    "Psi4Engine",
    "PyfockEngine",
    "PERIODIC_ENGINE_IDS",
    "PyscfEngine",
    "QEEngine",
    "QuantumEngine",
    "SEAM_ENGINE_IDS",
    "UnsupportedCapabilityError",
    "VALID_ENGINE_PREFERENCES",
    "XtbEngine",
    "build_psi4_engine",
    "build_pyfock_engine",
    "build_pyscf_engine",
    "is_psi4_available",
    "build_qe_engine",
    "build_xtb_engine",
    "resolve_periodic_engine",
    "is_pyfock_available",
    "is_pyscf_available",
    "is_qe_available",
    "is_xtb_available",
    "list_engines",
    "resolve_engine",
    "run_calc",
]
