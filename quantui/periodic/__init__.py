"""Periodic (crystal) calculations: structures, k-points, Quantum ESPRESSO.

Headless API::

    from quantui.periodic import build_crystal, run_qe
    result = run_qe(build_crystal("Si"), "bands_dos")
    print("\\n".join(result.summary_lines()))

ASE is required for reading structure files, the crystal library and band
paths; pw.x (Quantum ESPRESSO) and the SSSP pseudopotentials are required to
run (``conda install -c conda-forge qe sssp``).
"""

from __future__ import annotations

from .analysis import BandGap, DensityOfStates, band_gap, gaussian_dos
from .kpoints import BandPath, band_path, kgrid_from_spacing
from .library import CRYSTAL_LIBRARY, build_crystal, list_crystals
from .pseudo import PseudoError, choose_pseudopotentials, find_pseudo_dir
from .results import BandStructure, PeriodicResult
from .structure import Crystal, CrystalError, load_crystal
from .workflow import (
    PERIODIC_CALC_STEPS,
    PwRunError,
    default_mpi_procs,
    mpi_launcher,
    pw_command,
    run_qe,
)

__all__ = [
    "BandGap",
    "BandPath",
    "BandStructure",
    "CRYSTAL_LIBRARY",
    "Crystal",
    "CrystalError",
    "DensityOfStates",
    "PERIODIC_CALC_STEPS",
    "PeriodicResult",
    "PseudoError",
    "PwRunError",
    "band_gap",
    "band_path",
    "build_crystal",
    "choose_pseudopotentials",
    "find_pseudo_dir",
    "gaussian_dos",
    "kgrid_from_spacing",
    "list_crystals",
    "load_crystal",
    "default_mpi_procs",
    "mpi_launcher",
    "pw_command",
    "run_qe",
]
