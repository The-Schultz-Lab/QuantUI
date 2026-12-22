"""
QuantUI Configuration Module

Configuration constants and defaults for the local teaching interface.
SLURM resource limits, job history paths, and cluster settings have been
removed — this version runs calculations in the current Jupyter session.
"""

from pathlib import Path
from typing import Any, Dict, Tuple

# Project root
PROJECT_ROOT = Path(__file__).parent.parent

# Supported quantum chemistry methods
SUPPORTED_METHODS = [
    "RHF",
    "UHF",
    "B3LYP",
    "PBE",
    "PBE0",
    "M06-2X",
    "wB97X-D3(BJ)",
    "CAM-B3LYP",
    "M06-L",
    "HSE06",
    "PBE-D3",
    "MP2",
    "CCSD",
    "CCSD(T)",
]

# Post-HF wavefunction methods. Single-point-only in QuantUI: session_calc.py
# is the only entry point that special-cases them (an RHF/ROHF reference,
# auto-dispatched by PySCF's scf.RHF() factory for open-shell input, plus an
# mp.MP2/cc.CCSD post-SCF step). optimizer.py, freq_calc.py, tddft_calc.py,
# and nmr_calc.py have no such special-casing — without an early guard,
# selecting one of these methods there falls through to the DFT branch,
# which sets e.g. mf.xc = "CCSD" and fails deep inside PySCF with a cryptic
# "LibXCFunctional: name 'CCSD' not found" instead of a clear message.
POST_HF_METHODS: frozenset = frozenset({"MP2", "CCSD", "CCSD(T)"})

# Educational metadata for each method — shown to students in the UI
METHOD_INFO = {
    "RHF": {
        "type": "hf",
        "label": "RHF — Restricted Hartree-Fock",
        "description": (
            "Classical wavefunction method for closed-shell molecules. "
            "All electrons are paired; no electron correlation beyond mean-field. "
            "Fast and exact within HF theory."
        ),
        "use_for": "Closed-shell molecules with all electrons paired (singlet state).",
    },
    "UHF": {
        "type": "hf",
        "label": "UHF — Unrestricted Hartree-Fock",
        "description": (
            "HF for open-shell systems. Alpha and beta electrons occupy "
            "different spatial orbitals. Can suffer from spin contamination."
        ),
        "use_for": "Radicals, triplet states, any molecule with unpaired electrons.",
    },
    "B3LYP": {
        "type": "dft",
        "label": "B3LYP — DFT Hybrid Functional",
        "description": (
            "The most widely used DFT functional. Mixes HF exchange (20%) with "
            "Becke exchange and Lee-Yang-Parr correlation. Good all-around accuracy "
            "at moderate cost."
        ),
        "use_for": "General organic chemistry, ground state geometries and energetics.",
    },
    "PBE": {
        "type": "dft",
        "label": "PBE — DFT GGA Functional",
        "description": (
            "Generalized gradient approximation functional. No HF exchange, so "
            "faster than hybrids. Works well for larger systems and metals."
        ),
        "use_for": "Large molecules, solid-state systems, when speed matters most.",
    },
    "PBE0": {
        "type": "dft",
        "label": "PBE0 — DFT Hybrid Functional",
        "description": (
            "Hybrid version of PBE with 25% HF exchange. More accurate than "
            "pure PBE for most molecular properties; similar cost to B3LYP."
        ),
        "use_for": "General purpose; better charge-transfer and band gaps than B3LYP.",
    },
    "M06-2X": {
        "type": "dft",
        "label": "M06-2X — Meta-Hybrid DFT",
        "description": (
            "Minnesota meta-hybrid functional with 54% HF exchange. Excellent "
            "for thermochemistry and reaction barrier heights in organic systems. "
            "Not recommended for transition metals."
        ),
        "use_for": "Organic reaction energies, conformational analysis, barrier heights.",
    },
    "wB97X-D3(BJ)": {
        "type": "dft",
        "label": "wB97X-D3(BJ) — Range-Separated Hybrid + D3(BJ) Dispersion",
        "description": (
            "Range-separated hybrid (the \u03c9B97X-V exchange-correlation part, "
            "without its VV10 term) with Grimme's D3 dispersion correction and "
            "Becke\u2013Johnson damping (Najibi & Goerigk, 2018). Dispersion "
            "enters energies, forces and frequencies. Good for non-covalent "
            "interactions, charge-transfer excitations, and systems where "
            "long-range exchange matters. Needs pyscf-dispersion; without it "
            "the run is labelled as missing its dispersion term."
        ),
        "use_for": "Non-covalent interactions, excited states, large organic molecules.",
    },
    "CAM-B3LYP": {
        "type": "dft",
        "label": "CAM-B3LYP — Coulomb-Attenuating B3LYP",
        "description": (
            "Range-separated version of B3LYP. More reliable than B3LYP for "
            "charge-transfer excited states and Rydberg transitions. "
            "Good general-purpose alternative to B3LYP."
        ),
        "use_for": "Charge-transfer states, UV-Vis spectra, long-range interactions.",
    },
    "M06-L": {
        "type": "dft",
        "label": "M06-L — Local Meta-GGA DFT",
        "description": (
            "Local (no HF exchange) Minnesota meta-GGA. Faster than hybrid "
            "functionals for the same system size. Good for transition metals "
            "and main-group thermochemistry."
        ),
        "use_for": "Larger molecules where hybrid cost is prohibitive; transition metals.",
    },
    "HSE06": {
        "type": "dft",
        "label": "HSE06 — Screened Hybrid DFT",
        "description": (
            "Heyd-Scuseria-Ernzerhof screened hybrid. Uses short-range HF exchange "
            "only, making it efficient for large systems. Often used for solids; "
            "also accurate for molecular band gaps."
        ),
        "use_for": "Band gaps, large molecules, when PBE0 is too expensive.",
    },
    "PBE-D3": {
        "type": "dft",
        "label": "PBE-D3 — PBE + D3 Dispersion Correction",
        "description": (
            "PBE GGA functional with Grimme's D3 empirical dispersion correction "
            "(zero damping, Grimme 2010). "
            "Dramatically improves non-covalent interaction energies over plain PBE "
            "at negligible extra cost."
        ),
        "use_for": "Van der Waals complexes, stacking interactions, large organic molecules.",
    },
    "MP2": {
        "type": "wavefunction",
        "label": "MP2 — 2nd-Order Møller-Plesset",
        "description": (
            "Post-HF wavefunction method that adds electron correlation via 2nd-order "
            "perturbation theory. More accurate than HF for energetics and geometries, "
            "but scales as O(N⁵). Avoid for molecules with > ~20 heavy atoms."
        ),
        "use_for": "Accurate energetics for small closed-shell molecules; bond dissociation.",
    },
    "CCSD": {
        "type": "wavefunction",
        "label": "CCSD — Coupled Cluster with Singles and Doubles",
        "description": (
            "Post-HF coupled-cluster method that includes all single and double "
            "excitations from the HF reference. Usually more accurate than MP2 for "
            "single-reference systems, but without the perturbative triples that "
            "make CCSD(T) the 'gold standard'. Scales as O(N⁶). Memory and runtime both grow steeply with basis size; "
            "expect very small molecules (~10 heavy atoms or fewer) only."
        ),
        "use_for": "High-accuracy benchmarks for small closed-shell molecules.",
    },
    "CCSD(T)": {
        "type": "wavefunction",
        "label": "CCSD(T) — CCSD with Perturbative Triples",
        "description": (
            "Adds a perturbative correction for connected triple excitations on top of "
            "CCSD. Routinely called the 'gold standard' of single-reference electronic "
            "structure when paired with a large basis set. Scales as O(N⁷); the (T) "
            "correction alone is typically the cost bottleneck. Reserve for the "
            "smallest molecules where benchmark-quality energies are required."
        ),
        "use_for": "Reference-quality energies and barrier heights for tiny molecules.",
    },
}

# Supported basis sets
SUPPORTED_BASIS_SETS = [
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
    "LANL2DZ",
]

# Basis sets above that carry diffuse functions — needed for anions (including
# radical anions), lone-pair-rich and weakly bound species. One per family:
# Pople ``+`` / ``++``, Dunning ``aug-``, Karlsruhe ``D`` suffix. def2-SVPD is
# the only one with ECPs, so it is the diffuse choice for heavy elements.
DIFFUSE_BASIS_SETS = frozenset({"6-31+G*", "6-31++G**", "aug-cc-pVDZ", "def2-SVPD"})


def is_diffuse_basis(basis: str) -> bool:
    """True if *basis* is one of the supported diffuse sets (either notation).

    ``6-31+G(d)`` is the same basis as ``6-31+G*``, so the parenthesis
    spelling counts too.
    """
    if basis in DIFFUSE_BASIS_SETS:
        return True
    return any(pople_notation_alias(b) == basis for b in DIFFUSE_BASIS_SETS)


def pople_notation_alias(basis: str) -> str:
    """Return the parenthesis spelling of a starred Pople basis, else ``""``.

    ``6-31G*`` and ``6-31G(d)`` are the *same basis set* written two ways, and a
    student who learned one notation has no way to know the other is not a
    different, missing option. Both spellings are accepted by PySCF (verified
    2026-07-29: identical AO counts for the ``*``/``(d)`` and ``**``/``(d,p)``
    pairs), so either is safe to show and to type.

    The mapping is purely notational, so it is derived rather than tabulated —
    that way it also covers names not currently in ``SUPPORTED_BASIS_SETS``
    (``6-311G**``, ``6-31+G*``, …) if the dropdown grows:

    - trailing ``**`` → ``(d,p)`` — polarisation on heavy atoms *and* hydrogens
    - trailing ``*``  → ``(d)``   — polarisation on heavy atoms only

    Returns an empty string for anything without a trailing star (``6-31G``,
    ``STO-3G``, ``cc-pVDZ``, ``def2-SVP``), which have no alternate spelling.
    """
    if basis.endswith("**"):
        return f"{basis[:-2]}(d,p)"
    if basis.endswith("*"):
        return f"{basis[:-1]}(d)"
    return ""


# Implicit solvent options — name → dielectric constant (ε)
SOLVENT_OPTIONS: Dict[str, float] = {
    "Water": 78.39,
    "Ethanol": 24.55,
    "THF": 7.58,
    "DMSO": 46.70,
    "Acetonitrile": 35.69,
}

# Optical (high-frequency) dielectric constants, eps_inf = n_D^2 at 20 C,
# for non-equilibrium solvation of vertical excitations (TD-DFT): only the
# solvent's electrons can follow a fast electronic transition. Refractive
# indices: water 1.3330, ethanol 1.3611, THF 1.4072, DMSO 1.4793,
# acetonitrile 1.3442 (CRC Handbook).
SOLVENT_OPTICAL_EPS: Dict[str, float] = {
    "Water": 1.777,
    "Ethanol": 1.853,
    "THF": 1.980,
    "DMSO": 2.188,
    "Acetonitrile": 1.807,
}

# TMS isotropic shielding reference constants for NMR chemical shift computation.
# Key: "method/basis" → {element: σ_TMS (ppm)}.  δ = σ_TMS − σ_molecule.
# Computed with QuantUI itself (run_nmr_calc, PySCF GIAO) on TMS optimized at
# the same level (optimize_geometry, fmax 0.01 eV/Å; Td), so TMS comes out at
# δ = 0 and the table is consistent with the shieldings it is subtracted from.
# The previous literature-style values did not match this GIAO code: TMS gave
# δ(13C) = −7.7 ppm at B3LYP/6-31G* and −52 ppm at RHF/STO-3G (audit SCF-1).
# Recompute every row if the NMR code, PySCF or pyscf-properties changes the
# shieldings (tests/test_nmr_tms_reference.py checks the RHF/STO-3G row).
NMR_REFERENCE_SHIELDINGS: Dict[str, Dict[str, float]] = {
    "B3LYP/6-31G*": {"H": 32.19, "C": 190.22},
    "B3LYP/6-311G**": {"H": 32.01, "C": 184.49},
    "B3LYP/cc-pVDZ": {"H": 31.31, "C": 192.19},
    "B3LYP/def2-SVP": {"H": 31.37, "C": 189.07},
    "RHF/6-31G*": {"H": 32.93, "C": 202.04},
    "RHF/STO-3G": {"H": 33.75, "C": 249.43},
    "PBE0/6-31G*": {"H": 32.12, "C": 195.06},
    "PBE/6-31G*": {"H": 31.75, "C": 189.09},
}
NMR_DEFAULT_REFERENCE: Dict[str, float] = dict(NMR_REFERENCE_SHIELDINGS["B3LYP/6-31G*"])

# Default calculation settings
DEFAULT_METHOD = "RHF"
DEFAULT_BASIS = "6-31G"
DEFAULT_CHARGE = 0
DEFAULT_MULTIPLICITY = 1

# Geometry optimization defaults
DEFAULT_FMAX: float = 0.05  # eV/Å force convergence threshold
DEFAULT_OPT_STEPS: int = 200  # maximum BFGS optimizer steps

# Widget styling
WIDGET_LAYOUT = {
    "width": "400px",
}

DESCRIPTION_WIDTH = "150px"

# Two-pane workspace: the persistent 3D viewer beside the
# tabs renders smaller than the 600×500 tab viewers so the tab pane keeps room
# for its content. Below WORKSPACE_STACK_BELOW_PX of window width the two panes
# stack (viewer on top) — see app_workspace.WORKSPACE_CSS.
WORKSPACE_VIEWER_WIDTH: int = 440
WORKSPACE_VIEWER_HEIGHT: int = 320
WORKSPACE_STACK_BELOW_PX: int = 1100
# Atom list scroll height (rows beyond this scroll inside the list).
WORKSPACE_ATOM_LIST_MAX_HEIGHT = "240px"

# ── External structure resolvers ─────────────────────────────────────────────
# Network + throttle settings shared by the PubChem client (and, later, the
# NCI CACTUS resolver). All timeouts/limits live here per constraint #5.
PUBCHEM_TIMEOUT_S: float = 15.0  # per-request HTTP timeout
PUBCHEM_AVAILABILITY_TIMEOUT_S: float = 5.0  # quick reachability probe
PUBCHEM_MAX_RETRIES: int = 3  # bounded retries on 503 / throttling
PUBCHEM_BACKOFF_BASE_S: float = 0.5  # exponential back-off base (×2**attempt)
PUBCHEM_BACKOFF_MAX_S: float = 8.0  # cap on a single back-off sleep
# Proactive client-side rate limit. PUG-REST allows ~5 req/s; stay conservative
# so a classroom of simultaneous users doesn't trip the server-side throttle.
PUBCHEM_MIN_REQUEST_INTERVAL_S: float = 0.25

# NCI CACTUS Chemical Identifier Resolver — chained fallback after PubChem
# (resolves name / CAS / InChI / SMILES → 3D SDF; no API key). CACTUS is often
# slow/down, so keep the read timeout short — it's only a fallback and must not
# hang the search. Connect timeout fails fast when the host is unreachable.
CACTUS_TIMEOUT_S: float = 8.0
CACTUS_CONNECT_TIMEOUT_S: float = 4.0

# Bohr radius, in Angstrom — the exact value ``pyscf.data.nist.BOHR`` uses
# internally, so unit conversions here stay consistent with what PySCF
# actually computed with. (optimizer.py and freq_calc.py used to each
# hand-type their own slightly different literal for this.)
BOHR_TO_ANGSTROM: float = 0.52917721092

# Energy conversions from the hartree (CODATA 2018): Eh = 27.211386245988 eV
# = 4.3597447222071e-18 J; times the Avogadro constant (exact,
# 6.02214076e23 /mol) = 2625.4996394799 kJ/mol; over 4.184 kJ/kcal
# (thermochemical calorie, exact) = 627.5094740631 kcal/mol. One source for
# the Compare tab's reaction energies and the comparison table.
HARTREE_TO_EV: float = 27.211386245988
HARTREE_TO_KJ_MOL: float = 2625.4996394799
HARTREE_TO_KCAL_MOL: float = 627.5094740631

# Bundled-library size budget + heavy-atom ceilings.
# These are QC *starting* geometries, so keep them runnable in a classroom.
LIBRARY_SIZE_BUDGET_BYTES: int = 10 * 1024 * 1024  # 10 MB
LIBRARY_HEAVY_ATOM_CEILING_CURATED: int = 30  # named drugs run a bit larger
LIBRARY_HEAVY_ATOM_CEILING_BULK: int = 9  # QM9 caps here anyway

# Common chemical name → Hill formula, for History search.
# The bundled QM9-derived library names its simplest molecules by formula
# (benzene is stored as "C6H6", water as "H2O", …), so a name search can't
# resolve them via the library. This curated map fills that gap for classroom
# staples; named organics the library *does* carry (toluene, aspirin, caffeine)
# resolve via an exact library-name lookup instead — see
# ``app_history.resolve_query_formulas``. Formulas are Hill notation matching
# ``Molecule.get_formula`` exactly (no-carbon formulas are fully alphabetical,
# so ammonia is "H3N", sulfur dioxide "O2S", hydrogen fluoride "FH").
COMMON_NAME_TO_FORMULA: Dict[str, str] = {
    "hydrogen": "H2",
    "oxygen": "O2",
    "nitrogen": "N2",
    "chlorine": "Cl2",
    "fluorine": "F2",
    "water": "H2O",
    "ammonia": "H3N",
    "methane": "CH4",
    "carbon dioxide": "CO2",
    "carbon monoxide": "CO",
    "hydrogen fluoride": "FH",
    "hydrogen chloride": "ClH",
    "hydrogen peroxide": "H2O2",
    "hydrogen cyanide": "CHN",
    "ozone": "O3",
    "nitric oxide": "NO",
    "nitrogen dioxide": "NO2",
    "sulfur dioxide": "O2S",
    "hydrogen sulfide": "H2S",
    "benzene": "C6H6",
    "ethane": "C2H6",
    "ethylene": "C2H4",
    "ethene": "C2H4",
    "acetylene": "C2H2",
    "ethyne": "C2H2",
    "propane": "C3H8",
    "butane": "C4H10",
    "methanol": "CH4O",
    "ethanol": "C2H6O",
    "formaldehyde": "CH2O",
    "acetaldehyde": "C2H4O",
    "formic acid": "CH2O2",
    "acetic acid": "C2H4O2",
    "acetone": "C3H6O",
    "propene": "C3H6",
    "propyne": "C3H4",
    "glycine": "C2H5NO2",
    "urea": "CH4N2O",
    "phosphine": "H3P",
    "silane": "H4Si",
}

# Molecule presets — bundled library.
# The former inline literal now lives in the indexed package-data store
# (quantui/data/library/library.sqlite, seeded from
# quantui/data/manifests/presets.json). ``config.MOLECULE_LIBRARY`` is a lazy
# back-compat shim resolved via module ``__getattr__`` (PEP 562): on first
# access it loads the curated/preset entries from the store in the original
# {formula: {atoms, coordinates, charge, multiplicity, description}} shape, so
# every existing consumer keeps working unchanged.
MOLECULE_LIBRARY: Dict[str, Dict[str, Any]]  # populated lazily by __getattr__


def __getattr__(name: str) -> Any:
    if name == "MOLECULE_LIBRARY":
        from quantui.molecule_library import get_preset_dict

        return get_preset_dict()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# Atomic numbers for the full periodic table (Z=1..118). Single source of
# truth for element validity + electron counting — previously QuantUI only
# recognized elements up to Kr (Z=36), which rejected valid structures
# resolved via PubChem/CACTUS/SMILES for any heavier element (iodine in
# thyroxine, tin/antimony in organometallics, gold/platinum complexes,
# etc.), even though the "Invalid atom symbol" error text in molecule.py
# explicitly listed iodine as a supported example.
ATOMIC_NUMBERS: Dict[str, int] = {
    "H": 1,
    "He": 2,
    "Li": 3,
    "Be": 4,
    "B": 5,
    "C": 6,
    "N": 7,
    "O": 8,
    "F": 9,
    "Ne": 10,
    "Na": 11,
    "Mg": 12,
    "Al": 13,
    "Si": 14,
    "P": 15,
    "S": 16,
    "Cl": 17,
    "Ar": 18,
    "K": 19,
    "Ca": 20,
    "Sc": 21,
    "Ti": 22,
    "V": 23,
    "Cr": 24,
    "Mn": 25,
    "Fe": 26,
    "Co": 27,
    "Ni": 28,
    "Cu": 29,
    "Zn": 30,
    "Ga": 31,
    "Ge": 32,
    "As": 33,
    "Se": 34,
    "Br": 35,
    "Kr": 36,
    "Rb": 37,
    "Sr": 38,
    "Y": 39,
    "Zr": 40,
    "Nb": 41,
    "Mo": 42,
    "Tc": 43,
    "Ru": 44,
    "Rh": 45,
    "Pd": 46,
    "Ag": 47,
    "Cd": 48,
    "In": 49,
    "Sn": 50,
    "Sb": 51,
    "Te": 52,
    "I": 53,
    "Xe": 54,
    "Cs": 55,
    "Ba": 56,
    "La": 57,
    "Ce": 58,
    "Pr": 59,
    "Nd": 60,
    "Pm": 61,
    "Sm": 62,
    "Eu": 63,
    "Gd": 64,
    "Tb": 65,
    "Dy": 66,
    "Ho": 67,
    "Er": 68,
    "Tm": 69,
    "Yb": 70,
    "Lu": 71,
    "Hf": 72,
    "Ta": 73,
    "W": 74,
    "Re": 75,
    "Os": 76,
    "Ir": 77,
    "Pt": 78,
    "Au": 79,
    "Hg": 80,
    "Tl": 81,
    "Pb": 82,
    "Bi": 83,
    "Po": 84,
    "At": 85,
    "Rn": 86,
    "Fr": 87,
    "Ra": 88,
    "Ac": 89,
    "Th": 90,
    "Pa": 91,
    "U": 92,
    "Np": 93,
    "Pu": 94,
    "Am": 95,
    "Cm": 96,
    "Bk": 97,
    "Cf": 98,
    "Es": 99,
    "Fm": 100,
    "Md": 101,
    "No": 102,
    "Lr": 103,
    "Rf": 104,
    "Db": 105,
    "Sg": 106,
    "Bh": 107,
    "Hs": 108,
    "Mt": 109,
    "Ds": 110,
    "Rg": 111,
    "Cn": 112,
    "Nh": 113,
    "Fl": 114,
    "Mc": 115,
    "Lv": 116,
    "Ts": 117,
    "Og": 118,
}


def electron_count(atoms: Any, charge: int) -> int:
    """Total electrons for element symbols *atoms* at *charge*.

    The one electron count: Molecule, the multiplicity
    suggestion, the XYZ loader and the SLURM resource estimate all use it.
    Symbols are title-cased (``"cl"`` → ``"Cl"``); an unknown symbol counts 0.
    """
    nuclear = sum(ATOMIC_NUMBERS.get(str(atom).strip().title(), 0) for atom in atoms)
    return nuclear - int(charge)


# Valid atomic symbols — every element in ATOMIC_NUMBERS. Derived rather
# than hand-maintained separately so the two can never drift apart again.
VALID_ATOMS = list(ATOMIC_NUMBERS.keys())

# Quick-start templates for the notebook UI
# The `notes` and `learning_goals` fields are shown to students.
# The `calc_settings` fields pre-fill the method/basis dropdowns.
QUICK_START_TEMPLATES: Dict[str, Dict[str, Any]] = {
    "beginner_water": {
        "name": "Beginner: Water Molecule",
        "description": "Perfect first calculation — fast and reliable",
        "molecule": {
            "xyz": "O  0.0  0.0  0.0\nH  0.757  0.587  0.0\nH  -0.757  0.587  0.0",
            "charge": 0,
            "multiplicity": 1,
        },
        "calc_settings": {"method": "RHF", "basis": "6-31G"},
        "notes": "Water (H2O) with 6-31G basis. Expected energy: ~-76.03 Ha.",
        "learning_goals": [
            "Run your first local calculation",
            "Understand basic molecule structure",
            "See SCF convergence in action",
        ],
    },
    "basis_comparison": {
        "name": "Learn: Basis Set Effect (CO2)",
        "description": "Compare different basis sets on carbon dioxide",
        "molecule": {
            "xyz": "C  0.0  0.0  0.0\nO  1.16  0.0  0.0\nO  -1.16  0.0  0.0",
            "charge": 0,
            "multiplicity": 1,
        },
        "calc_settings": {"method": "RHF", "basis": "STO-3G"},
        "notes": "Try with STO-3G first, then re-run with 6-31G to see the difference!",
        "learning_goals": [
            "Understand basis set accuracy trade-offs",
            "Compare computational costs",
            "See energy convergence with basis size",
        ],
    },
    "radical_oxygen": {
        "name": "Advanced: Oxygen Radical (O2)",
        "description": "Learn about multiplicity with triplet oxygen",
        "molecule": {
            "xyz": "O  0.0  0.0  0.0\nO  1.21  0.0  0.0",
            "charge": 0,
            "multiplicity": 3,
        },
        "calc_settings": {"method": "UHF", "basis": "6-31G"},
        "notes": "O2 has two unpaired electrons (triplet state). Try mult=1 first to see it fail!",
        "learning_goals": [
            "Understand multiplicity for radicals",
            "Learn UHF vs RHF",
            "See why O2 is paramagnetic",
        ],
    },
    "benzene": {
        "name": "Intermediate: Benzene Ring",
        "description": "Medium-sized aromatic molecule",
        "molecule": {
            "xyz": (
                "C  0.000  1.396  0.000\nC  1.209  0.698  0.000\nC  1.209 -0.698  0.000\n"
                "C  0.000 -1.396  0.000\nC -1.209 -0.698  0.000\nC -1.209  0.698  0.000\n"
                "H  0.000  2.479  0.000\nH  2.147  1.240  0.000\nH  2.147 -1.240  0.000\n"
                "H  0.000 -2.479  0.000\nH -2.147 -1.240  0.000\nH -2.147  1.240  0.000"
            ),
            "charge": 0,
            "multiplicity": 1,
        },
        "calc_settings": {"method": "RHF", "basis": "6-31G"},
        "notes": "Benzene (C6H6) — classic aromatic molecule. Larger system, takes longer locally.",
        "learning_goals": [
            "Work with larger molecules",
            "Understand aromatic systems",
            "See how calculation time scales with molecule size",
        ],
    },
}

# Crystals tab (Quantum ESPRESSO, M-QE)
#: Display label → periodic calc_type (quantui.periodic.run_qe).
PERIODIC_CALC_TYPES: Dict[str, str] = {
    "Band structure + DOS": "bands_dos",
    "Band structure": "band_structure",
    "Density of states": "dos",
    "Energy only (SCF)": "single_point",
}
#: k-point quality → (SCF spacing, DOS spacing) in Å⁻¹. Standard matches
#: quantui.periodic.kpoints defaults; Quick is for metals/magnets in class.
PERIODIC_KPOINT_PRESETS: Dict[str, Tuple[float, float]] = {
    "Quick": (0.30, 0.15),
    "Standard": (0.20, 0.10),
    "Fine": (0.15, 0.07),
}
PERIODIC_DEFAULT_KPOINT_PRESET = "Standard"
#: Sub-folder of the results folder for crystal runs. History lists only the
#: results folder's direct children with a molecular result.json, so these
#: stay out of it until periodic results join History.
PERIODIC_RESULTS_SUBDIR = "crystals"
#: File types the Crystals tab accepts for upload.
PERIODIC_UPLOAD_ACCEPT = ".cif,.vasp,.poscar,.xsf,.in,.pwi,.extxyz,.xyz,POSCAR,CONTCAR"

# Logging configuration
LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

# PySCF calculation script template
# Used by calculator.py to generate a standalone .py file students can
# download and run independently ("Export Script" feature).
PYSCF_SCRIPT_TEMPLATE = """#!/usr/bin/env python3
\"\"\"
PySCF Calculation Script
Generated by QuantUI

Calculation: {job_name}
Method: {method}
Basis: {basis}
Calculation type: {calc_type_label}
{scope_note}\"\"\"

import sys
from pathlib import Path
from pyscf import gto, scf, dft
import numpy as np

def _run_scf_with_rescue(mf):
    # Standalone copy of QuantUI's shared SCF-rescue helper
    # (quantui.scf_robust.run_scf_with_rescue) -- no QuantUI import here,
    # this script only depends on pyscf/numpy. Retries a non-converged SCF
    # via a same-basis bootstrap density, then a level-shift fallback,
    # before reporting the unconverged result as-is. A calculation that
    # converges on the first attempt is unaffected.
    energy = mf.kernel()
    if mf.converged:
        return energy
    print("SCF did not converge on first attempt -- retrying with a "
          "same-basis HF/UHF bootstrap density.")
    bootstrap = scf.UHF(mf.mol) if mf.mol.spin != 0 else scf.RHF(mf.mol)
    bootstrap.verbose = 0
    bootstrap.kernel()
    energy = mf.kernel(dm0=bootstrap.make_rdm1())
    if mf.converged:
        print("Bootstrap rescue succeeded.")
        return energy
    print("Bootstrap alone did not converge -- retrying with "
          "level_shift=0.3, init_guess='atom', max_cycle=100.")
    mf.level_shift = 0.3
    mf.init_guess = 'atom'
    mf.max_cycle = max(mf.max_cycle, 100)
    energy = mf.kernel()
    if mf.converged:
        print("Level-shift rescue succeeded.")
    else:
        print("WARNING: still not converged after both rescue stages. "
              "Reporting the unconverged result as-is.")
    return energy


def main():
    # Define molecule
    mol = gto.Mole()
    mol.atom = '''
{geometry}
    '''
    mol.basis = '{basis}'
    # The resolved ECP mapping (e.g. {{'Na': 'LANL2DZ'}} for
    # LANL2DZ/def2 heavy elements, {{}} for an all-electron basis). Without
    # this a heavy-element system runs all-electron here — a different
    # Hamiltonian than the in-app calculation, not just numerical noise.
    mol.ecp = {ecp}
    mol.charge = {charge}
    mol.spin = {spin}
    mol.verbose = 4  # Detailed output
    mol.build()

    print("=" * 60)
    print("Molecule Information")
    print("=" * 60)
    print(f"Number of electrons: {{mol.nelectron}}")
    print(f"Nuclear repulsion energy: {{mol.energy_nuc():.8f}} Ha")
    print()

    # Run calculation
    print("=" * 60)
    print("Starting {method}/{basis} Calculation")
    print("=" * 60)

    try:
        method = '{method}'
        # Display name → PySCF xc string + external D3 dispersion where
        # needed. Matches quantui/session_calc.py resolve_xc + maybe_apply_d3.
        # PBE-D3 adds zero-damping Grimme D3 and wB97X-D3(BJ) Becke-Johnson
        # damped D3 through mf.disp (needs pyscf-dispersion).
        # wB97X-D3(BJ) is the wB97X-V functional without its VV10 term.
        _XC_ALIAS = {{
            'M06-L': 'm06l',
            'wB97X-D3(BJ)': 'wb97x-v',
            'CAM-B3LYP': 'camb3lyp',
            'PBE-D3': 'pbe',
        }}
        _D3_VERSION = {{'PBE-D3': 'd3zero', 'wB97X-D3(BJ)': 'd3bj'}}

        if method == 'RHF':
            mf = scf.RHF(mol)
        elif method == 'UHF':
            mf = scf.UHF(mol)
        elif method in ('MP2', 'CCSD', 'CCSD(T)'):
            # Post-HF methods used to fall into the DFT branch
            # below, setting mf.xc = 'MP2'/'CCSD'/'CCSD(T)' directly and
            # failing with "LibXCFunctional: name '...' not found". The
            # reference is scf.RHF(mol) regardless of spin — a factory
            # that dispatches to true RHF for closed-shell (mol.spin == 0)
            # and to ROHF for open-shell — matching
            # quantui/session_calc.py's post-HF reference dispatch exactly.
            mf = scf.RHF(mol)
        else:
            # DFT: auto-select RKS/UKS based on spin
            mf = dft.RKS(mol) if mol.spin == 0 else dft.UKS(mol)
            mf.xc = _XC_ALIAS.get(method, method)
            if method == 'wB97X-D3(BJ)':
                mf.nlc = False  # no VV10: D3(BJ) replaces it
            if method in _D3_VERSION:
                try:
                    import pyscf.dispersion  # noqa: F401
                    mf.disp = _D3_VERSION[method]
                except ImportError:
                    print(
                        "WARNING: pyscf-dispersion not installed; "
                        "running {{method}} without D3 dispersion."
                    )

{density_fit_block}{solvent_block}
        energy = _run_scf_with_rescue(mf)

        # MP2/CCSD/CCSD(T) correlation, mirroring
        # quantui/session_calc.py including its convergence
        # gating: post-HF work only runs on a converged reference, and
        # CCSD(T) triples only run if the CCSD amplitudes themselves
        # converged, rather than reporting a correlation "correction" on
        # top of a wrong or unconverged Hamiltonian.
        mp2_correlation = None
        ccsd_correlation = None
        ccsd_t_correction = None
        cc_converged = None
        if method == 'MP2':
            if mf.converged:
                from pyscf import mp as _mp
                _mp2 = _mp.MP2(mf)
                _e_corr, _ = _mp2.kernel()
                mp2_correlation = _e_corr
                energy += _e_corr
            else:
                print("Skipping MP2 -- reference SCF did not converge.")
        elif method in ('CCSD', 'CCSD(T)'):
            if mf.converged:
                from pyscf import cc as _cc
                _ccsd = _cc.CCSD(mf)
                _e_corr_ccsd, _, _ = _ccsd.kernel()
                cc_converged = bool(_ccsd.converged)
                ccsd_correlation = _e_corr_ccsd
                energy += _e_corr_ccsd
                if method == 'CCSD(T)':
                    if cc_converged:
                        _e_t = _ccsd.ccsd_t()
                        ccsd_t_correction = _e_t
                        energy += _e_t
                    else:
                        print(
                            "Skipping CCSD(T) triples -- CCSD amplitudes "
                            "did not converge."
                        )
            else:
                print("Skipping CCSD -- reference SCF did not converge.")

        # Overall success requires the reference SCF, and (when a coupled-
        # cluster method was requested) CCSD's own amplitude convergence.
        _overall_converged = mf.converged and (cc_converged is not False)

        if _overall_converged:
            print()
            print("=" * 60)
            print("Calculation Results")
            print("=" * 60)
            print(f"SCF converged: Yes")
            print(f"Total energy: {{energy:.8f}} Ha")
            if mp2_correlation is not None:
                print(f"  HF reference     : {{energy - mp2_correlation:.8f}} Ha")
                print(f"  MP2 correlation  : {{mp2_correlation:.8f}} Ha")
            if ccsd_correlation is not None:
                _hf_e = energy - ccsd_correlation - (ccsd_t_correction or 0.0)
                print(f"  HF reference       : {{_hf_e:.8f}} Ha")
                print(f"  CCSD correlation   : {{ccsd_correlation:.8f}} Ha")
                if ccsd_t_correction is not None:
                    print(f"  (T) triples        : {{ccsd_t_correction:.8f}} Ha")
            # UHF/UKS: mo_energy / mo_occ are (2, n_mo) arrays. As the app
            # does, report the frontier gap across both spin channels: the
            # highest occupied to the lowest empty orbital of either spin.
            mo_e = np.asarray(mf.mo_energy)
            mo_o = np.asarray(mf.mo_occ)
            _gap_label = "HOMO-LUMO gap"
            if mo_e.ndim == 1:
                mo_e, mo_o = mo_e[None, :], mo_o[None, :]
            else:
                _gap_label = "HOMO-LUMO gap (both spin channels)"
                if mo_o.sum() <= 1:  # one electron: the empty spin is not physical
                    _keep = [k for k in range(2) if (mo_o[k] > 0).any()]
                    mo_e, mo_o = mo_e[_keep], mo_o[_keep]
            _n = [int((o > 0).sum()) for o in mo_o]
            homos = [e[n - 1] for e, n in zip(mo_e, _n) if n > 0]
            lumos = [e[n] for e, n in zip(mo_e, _n) if n < len(e)]
            if homos and lumos:
                gap = float(min(lumos) - max(homos)) * 27.211386
                print(f"{{_gap_label}}: {{gap:.4f}} eV")
            print()
{post_scf_block}
            # Save results next to the script so the path is predictable.
            # quantui.orbital_visualization.
            # generate_cube_file() requires 'mol_atom'/'mol_basis' (raises
            # ValueError without them: "Re-run the calculation with the
            # updated script template") and reads an optional 'mo_occ' to
            # infer charge/spin for charged/open-shell molecules. This
            # template used to save neither, so a cube could never be
            # generated from a standalone-exported result without manually
            # re-running with a different template that doesn't exist.
            results_path = str(Path(__file__).parent / 'results.npz')
            np.savez(results_path,
                     energy=energy,
                     mo_energy=np.array(mf.mo_energy),
                     mo_coeff=np.array(mf.mo_coeff),
                     mo_occ=np.array(mf.mo_occ),
                     mol_atom=mol.atom,
                     mol_basis=str(mol.basis),
                     converged=mf.converged,
                     mp2_correlation_hartree=mp2_correlation,
                     ccsd_correlation_hartree=ccsd_correlation,
                     ccsd_t_correction_hartree=ccsd_t_correction,
                     cc_converged=cc_converged)
            print(f"Results saved to {{results_path}}")
            print("=" * 60)

            sys.exit(0)
        else:
            if not mf.converged:
                print("ERROR: SCF did not converge!")
            else:
                print("ERROR: CCSD did not converge!")
            sys.exit(1)

    except Exception as e:
        print(f"ERROR: Calculation failed with exception: {{e}}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()
"""

# Optional sections of PYSCF_SCRIPT_TEMPLATE (without them the export would
# write a gas-phase single point whatever the calculation was). Plain
# text, inserted with str.format, so braces here are literal Python.
SCRIPT_DENSITY_FIT_BLOCK = """
        # Density fitting (RI), as set in the app's Settings. Not used for
        # the post-HF methods, matching the app.
        if method not in ('MP2', 'CCSD', 'CCSD(T)'):
            mf = mf.density_fit()
"""

SCRIPT_SOLVENT_BLOCK = """
        # Implicit solvent: C-PCM, {name} (eps = {eps}), as in the app.
        from pyscf.solvent import PCM
        mf = PCM(mf)
        mf.with_solvent.eps = {eps}
"""

SCRIPT_FREQUENCY_BLOCK = """
            # Harmonic frequencies from the analytical Hessian (the app's
            # Frequency calculation; its finite-difference IR intensities and
            # Raman activities are not reproduced here). Frequencies are only
            # meaningful at an optimized geometry.
            from pyscf import symm
            from pyscf.hessian import thermo
            hess = mf.Hessian().kernel()
            freq_info = thermo.harmonic_analysis(mol, hess)
            print("Frequencies (cm^-1):")
            print(np.round(freq_info['freq_wavenumber'], 1))
            # Detect the rotational symmetry number at 0.01 Angstrom, as the
            # app does: PySCF's strict default gives sigma = 1 for slightly
            # distorted geometries and overstates the entropy.
            symm.geom.TOLERANCE = 0.01 / 0.52917721092
            tdata = thermo.thermo(mf, freq_info['freq_au'], 298.15, 101325)
            print(f"ZPVE:          {tdata['ZPE'][0]:.8f} Ha")
            print(f"H (298.15 K):  {tdata['H_tot'][0]:.8f} Ha")
            print(f"G (298.15 K):  {tdata['G_tot'][0]:.8f} Ha")
            print()
"""

SCRIPT_TDDFT_BLOCK = """
            # Excited states (the app's UV-Vis (TD-DFT) calculation). RHF/UHF
            # run TDHF/RPA, as in the app.
            td = mf.TDHF() if method in ('RHF', 'UHF') else mf.TDDFT()
{optical_eps}            td.nstates = {nstates}
            td.kernel()
            td.analyze()
            print()
"""

SCRIPT_OPTICAL_EPS_BLOCK = """            # Non-equilibrium solvation: excitations see the optical dielectric
            # (eps_inf = {eps_inf}), as in the app.
            if not getattr(td.with_solvent, 'equilibrium_solvation', False):
                td.with_solvent.reset()
                td.with_solvent.eps = {eps_inf}
                td.with_solvent.build()
"""

SCRIPT_SCOPE_NOTE = """
NOTE: QuantUI ran a {calc_type_label} calculation. This script reproduces
only the single-point SCF at the exported geometry, not that workflow.
"""

# ============================================================================
# Local Configuration Override (optional)
# ============================================================================
# Create config.local.py in the project root to override settings without
# modifying this tracked file. config.local.py is git-ignored.
#
# Supported overrides: PUBCHEM_API_KEY, DEBUG
#
# Example config.local.py:
#   PUBCHEM_API_KEY = "your-key-here"
#   DEBUG = True

import importlib.util  # noqa: E402

_local_config_path = PROJECT_ROOT / "config.local.py"

if _local_config_path.exists():
    spec = importlib.util.spec_from_file_location("config_local", _local_config_path)
    if spec and spec.loader:
        config_local = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(config_local)

        for attr in ("PUBCHEM_API_KEY", "DEBUG"):
            if hasattr(config_local, attr):
                value = getattr(config_local, attr)
                if value is not None:
                    globals()[attr] = value
