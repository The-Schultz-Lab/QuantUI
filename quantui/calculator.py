"""
QuantUI Calculator Module

Generates standalone PySCF Python scripts that students can download and
run independently. This is an "Export Script" feature — the primary
calculation path in QuantUI is session_calc.run_in_session(), not
batch script submission.
"""

import logging
from pathlib import Path
from typing import Dict, Optional

from . import config
from .molecule import Molecule

logger = logging.getLogger(__name__)


class PySCFCalculation:
    """
    Generates standalone PySCF scripts for a given molecule and method.

    The primary use in QuantUI is the "Export Script" button in the
    notebook, which lets students download a self-contained .py file they
    can study or run outside the notebook environment.
    """

    def __init__(
        self,
        molecule: Molecule,
        method: str = "RHF",
        basis: str = "6-31G",
    ):
        """
        Initialize a PySCF calculation.

        Args:
            molecule: Molecule object to calculate
            method: Calculation method (RHF, UHF)
            basis: Basis set name

        Raises:
            ValueError: If method is not supported
        """
        self.molecule = molecule
        # Match case-insensitively against the canonical (mixed-case)
        # SUPPORTED_METHODS list, but store the CANONICAL spelling — not
        # method.upper(). Several entries are mixed-case (e.g. "wB97X-D",
        # "CAM-B3LYP", "M06-L"); uppercasing turned "wB97X-D" into
        # "WB97X-D", which is in neither SUPPORTED_METHODS nor the xc-alias
        # tables the generated script relies on, breaking Export Script
        # and the educational-notes lookup for every mixed-case method.
        _method_upper = method.strip().upper()
        self.method = next(
            (m for m in config.SUPPORTED_METHODS if m.upper() == _method_upper),
            method,
        )
        self.basis = basis

        if self.method not in config.SUPPORTED_METHODS:
            raise ValueError(
                f"Method '{method}' not supported. "
                f"Supported methods: {', '.join(config.SUPPORTED_METHODS)}"
            )

        if self.basis not in config.SUPPORTED_BASIS_SETS:
            logger.warning(
                f"Basis set '{basis}' not in standard list. "
                f"Proceeding anyway, but it may not be available in PySCF."
            )

        logger.info(
            f"Initialized {self.method}/{self.basis} calculation for "
            f"{self.molecule.get_formula()}"
        )

    def generate_calculation_script(
        self,
        output_path: Path,
        *,
        calc_type: str = "single_point",
        solvent: Optional[str] = None,
        density_fit: bool = False,
        nstates: int = 10,
    ) -> str:
        """
        Generate a standalone Python script for the calculation.

        The script runs independently (no QuantUI required) and saves
        results to results.npz next to the script file.

        The script follows the app's settings — PCM *solvent*
        and *density_fit* — and adds the Hessian/thermochemistry section for
        ``"frequency"`` and the excited-state section for ``"tddft"``. Other
        calc types (geometry optimization, NMR, PES scan, reorganization
        energy) get the SCF at the exported geometry plus a note saying so.

        Args:
            output_path: Path where the script will be saved
            calc_type: QuantUI calc-type key (``"single_point"``,
                ``"frequency"``, ``"tddft"``, …)
            solvent: PCM solvent name, or None for gas phase
            density_fit: Whether the app runs with density fitting
            nstates: Excited states for ``"tddft"``

        Returns:
            str: The generated script content
        """
        geometry = self.molecule.to_pyscf_format()
        spin = self.molecule.multiplicity - 1
        formula = self.molecule.get_formula()
        job_name = f"{formula}_{self.method}_{self.basis}"

        # Embed the resolved ECP mapping so a heavy-element
        # system (e.g. NaH/LANL2DZ) reproduces the in-app electron count
        # instead of silently running all-electron with only the basis set.
        #
        # ecp_for_basis() imports pyscf (to call gto.basis.load_ecp()), but
        # generating this script is a platform-independent, PySCF-free
        # operation by design (the module docstring: "students can
        # download and run independently" — e.g. Windows without PySCF
        # generating a script meant to run on a Linux/WSL machine or
        # cluster). Windows CI caught this: a bare pyscf import here broke
        # script generation itself wherever PySCF isn't installed, not
        # just execution. Fall back to {} (this platform's own pre-F06
        # behavior — never worse than before the fix) when PySCF is
        # unavailable locally; any machine with PySCF still gets the
        # correct ECP mapping.
        try:
            from .inorganic_guards import ecp_for_basis

            ecp = ecp_for_basis(self.basis, self.molecule.atoms)
        except ImportError:
            logger.warning(
                "PySCF not installed on this machine; exported script's "
                "ECP mapping defaults to {} (all-electron). Heavy-element "
                "systems (e.g. LANL2DZ/def2 on Na and heavier) may need "
                "mol.ecp set manually before running the script."
            )
            ecp = {}

        sections = script_sections(
            calc_type, solvent=solvent, density_fit=density_fit, nstates=nstates
        )
        script_content = config.PYSCF_SCRIPT_TEMPLATE.format(
            chg_dispersion_block=(
                chg_dispersion_script_block()
                if self.method.upper() == "WB97X-D"
                else ""
            ),
            job_name=job_name,
            method=self.method,
            basis=self.basis,
            ecp=repr(ecp),
            geometry=geometry,
            charge=self.molecule.charge,
            spin=spin,
            **sections,
        )

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w", encoding="utf-8") as f:
            f.write(script_content)

        logger.info(f"Generated calculation script: {output_path}")
        return script_content

    def get_description(self) -> str:
        """
        Get a human-readable description of the calculation.

        Returns:
            str: Description string
        """
        method_names = {
            "RHF": "Restricted Hartree-Fock",
            "UHF": "Unrestricted Hartree-Fock",
        }
        method_full = method_names.get(self.method, self.method)
        return (
            f"{method_full} calculation of {self.molecule.get_formula()} "
            f"using {self.basis} basis set"
        )

    def get_educational_notes(self) -> str:
        """
        Get educational notes about the calculation method and basis set.

        Returns:
            str: Markdown-formatted educational description
        """
        notes = []

        info = config.METHOD_INFO.get(self.method)
        if info:
            notes.append(f"**{info['label']}**: {info['description']}")
            notes.append(f"*Best used for:* {info['use_for']}")

        if self.basis == "STO-3G":
            notes.append(
                "**STO-3G basis**: Minimal basis set — 3 Gaussians per orbital. "
                "Very fast but low accuracy. Good for learning, not research."
            )
        elif "6-31" in self.basis:
            note = (
                "**6-31G family**: Split-valence basis sets with a good balance of "
                "speed and accuracy. The * adds polarization functions for better "
                "description of molecular bonding and lone pairs."
            )
            # 6-31G* and 6-31G(d) are the same basis set in two notations; say so
            # rather than leave a reader thinking their textbook's spelling is a
            # different, unavailable option.
            if self.basis.startswith("6-311"):
                # Three digits after the dash = three functions per valence
                # orbital; a student comparing 6-31G** and 6-311G** should know
                # what the extra "1" buys.
                note += (
                    " **6-311G** is *triple-split valence*: each valence orbital "
                    "gets three functions instead of two, so it is larger and "
                    "slower than 6-31G but more flexible."
                )
            alias = config.pople_notation_alias(self.basis)
            if alias:
                note += (
                    f" Equivalently written **{alias}** — the same basis set, "
                    "either spelling is accepted."
                )
            notes.append(note)
        elif "cc-pV" in self.basis:
            notes.append(
                "**Correlation-consistent basis sets (cc-pVXZ)**: High-quality basis "
                "sets designed for systematic convergence. More expensive but more "
                "accurate; best paired with correlated methods."
            )
        elif "def2" in self.basis:
            notes.append(
                "**def2 basis sets**: Karlsruhe basis sets optimised for DFT. "
                "def2-SVP is a good default for DFT calculations; def2-TZVP gives "
                "near-complete-basis accuracy for most properties."
            )
        elif self.basis.upper().startswith("LANL"):
            notes.append(
                "**LANL2DZ**: A double-zeta basis with a Los Alamos effective "
                "core potential (ECP) on heavy elements — it replaces the core "
                "electrons of a heavy metal with a potential, making transition "
                "and heavy-metal calculations tractable. A common alternative to "
                "the def2 sets for the heaviest centres."
            )

        if config.is_diffuse_basis(self.basis):
            notes.append(
                "**Diffuse functions** (the +, aug- or D marker): extra, widely "
                "spread functions that describe electron density far from the "
                "nuclei — needed for anions, lone pairs and weakly bound species. "
                "They cost more and can slow SCF convergence."
            )
        elif self.molecule.charge < 0:
            notes.append(
                "**Anion without diffuse functions**: an anion's extra electron "
                "is loosely held and spreads far from the nuclei. Consider a "
                "diffuse basis (6-31+G*, 6-31++G**, aug-cc-pVDZ or def2-SVPD)."
            )

        if self.molecule.multiplicity > 1:
            notes.append(
                f"**Spin multiplicity {self.molecule.multiplicity}**: This molecule "
                f"has {self.molecule.multiplicity - 1} unpaired electron(s). "
                "UHF is appropriate for open-shell systems."
            )

        return "\n\n".join(notes)


def create_calculation(
    molecule: Molecule,
    method: str,
    basis: str,
) -> PySCFCalculation:
    """
    Factory function to create a PySCF calculation.

    Args:
        molecule: Molecule to calculate
        method: Calculation method
        basis: Basis set

    Returns:
        PySCFCalculation: Initialized calculation object
    """
    return PySCFCalculation(molecule=molecule, method=method, basis=basis)


#: Calc types whose QuantUI workflow the exported script reproduces in full.
SCRIPT_FULL_CALC_TYPES = frozenset({"single_point", "frequency", "tddft"})

_CALC_TYPE_LABELS = {
    "single_point": "Single Point",
    "geometry_opt": "Geometry Opt",
    "transition_state": "Transition State",
    "irc": "IRC",
    "frequency": "Frequency",
    "tddft": "UV-Vis (TD-DFT)",
    "nmr": "NMR Shielding",
    "pes_scan": "PES Scan",
    "reorganization_energy": "Reorganization Energy",
}


def chg_dispersion_script_block() -> str:
    """Source of :mod:`quantui.chg_dispersion` for a standalone script.

    The exported script must reproduce wB97X-D's dispersion term without
    importing QuantUI, so the (numpy + pyscf only) module is pasted in.
    """
    import inspect

    from . import chg_dispersion

    src = inspect.getsource(chg_dispersion)
    # A __future__ import is only legal at the top of a file.
    src = src.replace("from __future__ import annotations\n", "")
    return (
        "\n\n# ---- wB97X-D dispersion term (copy of quantui/chg_dispersion.py)"
        " ----\n" + src + "# ---- end of wB97X-D dispersion term ----\n"
    )


def script_sections(
    calc_type: str = "single_point",
    *,
    solvent: Optional[str] = None,
    density_fit: bool = False,
    nstates: int = 10,
) -> Dict[str, str]:
    """Template fields for the optional parts of the exported script.

    An unknown solvent name raises ``ValueError`` (same rule as the app).
    """
    label = _CALC_TYPE_LABELS.get(calc_type, calc_type)
    out = {
        "calc_type_label": label,
        "scope_note": (
            ""
            if calc_type in SCRIPT_FULL_CALC_TYPES
            else config.SCRIPT_SCOPE_NOTE.format(calc_type_label=label)
        ),
        "density_fit_block": config.SCRIPT_DENSITY_FIT_BLOCK if density_fit else "",
        "solvent_block": "",
        "post_scf_block": "",
    }
    name = None
    if solvent:
        from .session_calc import resolve_solvent

        name = resolve_solvent(solvent)
    if name is not None:
        out["solvent_block"] = config.SCRIPT_SOLVENT_BLOCK.format(
            name=name, eps=config.SOLVENT_OPTIONS[name]
        )
    if calc_type == "frequency":
        out["post_scf_block"] = config.SCRIPT_FREQUENCY_BLOCK
    elif calc_type == "tddft":
        eps_inf = config.SOLVENT_OPTICAL_EPS.get(name or "")
        optical = (
            config.SCRIPT_OPTICAL_EPS_BLOCK.format(eps_inf=eps_inf)
            if eps_inf is not None
            else ""
        )
        out["post_scf_block"] = config.SCRIPT_TDDFT_BLOCK.format(
            optical_eps=optical, nstates=int(nstates)
        )
    return out
