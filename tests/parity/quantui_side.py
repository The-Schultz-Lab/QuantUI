"""Run a parity case the way QuantUI's app does, and read back what it saved.

Molecular single points and optimizations go through
:func:`quantui.xcheck.runner.run_session_case` (engine layer, the app's
follow-up single point after an optimization, ``save_result`` and
``load_result``), so the values compared are the ones a student sees in a
saved result. Frequencies go through the engine layer and ``save_result``;
the vibrational data are read from the engine's result object, which is what
the app's IR panel and thermochemistry table show. Periodic runs go through
the engine layer (:func:`quantui.engines.run_calc` with a unit cell), which
writes ``result.json`` in its work folder.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

Coords = Sequence[Sequence[float]]


def run_molecular(
    engine: str,
    calc_type: str,
    method: str,
    basis: str,
    atoms: Sequence[str],
    coords: Coords,
    workdir: Path,
    *,
    charge: int = 0,
    multiplicity: int = 1,
    options: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], Any]:
    """Return ``(saved result.json as a dict, the engine's native result)``.

    The native result is ``None`` for single points and optimizations (the
    saved dict is what matters there).
    """
    from quantui.xcheck.cases import XCase

    case = XCase(
        case_id=f"parity-{engine}-{calc_type}",
        calc_type=calc_type,
        atoms=tuple(atoms),
        coords=tuple(tuple(float(v) for v in c) for c in coords),  # type: ignore[misc]
        method=method,
        basis=basis,
        charge=charge,
        multiplicity=multiplicity,
        options=dict(options or {}),
        paths=("session",),
        engines=(engine,),
    )
    if calc_type in ("single_point", "geometry_opt"):
        from quantui.xcheck.runner import run_session_case

        return run_session_case(case, workdir, engine), None
    if calc_type != "frequency":
        raise ValueError(f"no QuantUI runner for {calc_type!r}")

    from quantui.engines import EngineRequest, run_calc
    from quantui.molecule import Molecule
    from quantui.results_storage import load_result, save_result

    request = EngineRequest(
        request_id=case.case_id,
        calc_type="frequency",
        method=method,
        basis=basis,
        charge=charge,
        multiplicity=multiplicity,
        molecule={
            "atoms": list(atoms),
            "coordinates": [list(map(float, c)) for c in coords],
            "charge": charge,
            "multiplicity": multiplicity,
        },
        options=dict(options or {}),
        progress_stream=io.StringIO(),
        warm_start=False,
    )
    result = run_calc(request, engine)  # type: ignore[arg-type]
    if result.status != "success":
        raise RuntimeError(f"QuantUI {engine} frequency failed: {result.error}")
    native = result.to_session_result()
    saved = save_result(
        native,
        calc_type="frequency",
        results_dir=workdir / "results",
        molecule=Molecule(
            list(atoms), [list(map(float, c)) for c in coords], charge, multiplicity
        ),
    )
    return load_result(saved), native


def run_periodic(
    structure: Dict[str, Any],
    calc_type: str,
    workdir: Path,
    *,
    options: Optional[Dict[str, Any]] = None,
    multiplicity: int = 1,
) -> Tuple[Dict[str, Any], Any]:
    """Run a crystal through the QE engine; return ``(result.json, result)``."""
    import json

    from quantui.engines import EngineRequest, run_calc

    opts = {"workdir": str(workdir), **dict(options or {})}
    request = EngineRequest(
        request_id=f"parity-qe-{calc_type}",
        calc_type=calc_type,
        method="PBE",
        basis="SSSP-efficiency",
        charge=0,
        multiplicity=multiplicity,
        molecule=structure,
        options=opts,
        progress_stream=io.StringIO(),
        warm_start=False,
    )
    result = run_calc(request)
    if result.status != "success":
        raise RuntimeError(f"QuantUI QE {calc_type} failed: {result.error}")
    saved = json.loads((workdir / "result.json").read_text(encoding="utf-8"))
    return saved, result.native_result
