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

EnginePreference = Literal["auto", "pyscf", "pyfock", "psi4"]
VALID_ENGINE_PREFERENCES: tuple[str, ...] = ("auto", "pyscf", "pyfock", "psi4")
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
    return engines


def list_engines() -> list[EngineCapabilities]:
    """Return capability handshakes for every engine installed in this kernel."""
    return [engine.capabilities() for engine in _installed_engines()]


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
    1. Explicit ``preferred`` of ``pyscf``, ``pyfock`` or ``psi4`` when that
       engine is installed.
    2. ``auto`` (or ``None``): PySCF when both are installed; PyFock-only on
       native Windows when PySCF is missing; otherwise the sole installed engine.
       Psi4 is never an ``auto`` choice.
    """
    engines = _installed_engines()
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
    """Resolve an engine, validate its handshake, and run one request."""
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
    "PyscfEngine",
    "QuantumEngine",
    "UnsupportedCapabilityError",
    "VALID_ENGINE_PREFERENCES",
    "build_psi4_engine",
    "build_pyfock_engine",
    "build_pyscf_engine",
    "is_psi4_available",
    "is_pyfock_available",
    "is_pyscf_available",
    "list_engines",
    "resolve_engine",
    "run_calc",
]
