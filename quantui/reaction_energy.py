"""Reaction energies from saved results: ΔE, ΔH and ΔG.

A reaction is a list of :class:`Term` objects, each a saved result
(:class:`Species`) with a whole-number stoichiometric coefficient on the
reactant or product side::

    ΔX = Σ_products ν·X − Σ_reactants ν·X      (X = E, H or G)

* **ΔE** uses each result's total electronic energy (``energy_hartree``).
* **ΔH / ΔG** use the enthalpy and Gibbs energy a Frequency (or Transition
  State) result stores in ``spectra.ir.thermo``. Both already include that
  calculation's electronic energy (:class:`quantui.freq_calc.ThermoData`),
  so they are summed as they are. They are reported only when *every*
  species has them at the same temperature (within
  :data:`TEMPERATURE_MATCH_K`) and pressure (within
  :data:`PRESSURE_MATCH_ATM`); otherwise the result says which species are
  missing or which conditions differ.

A reaction whose element counts do not balance gets **no number** — the
counts on each side are reported instead. Different methods, basis sets,
solvents or a charge imbalance produce warnings, not refusals.

Unit conversions come from :mod:`quantui.config` (CODATA 2018). Pure
functions only: no widgets, no I/O, nothing written anywhere.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .config import HARTREE_TO_EV, HARTREE_TO_KCAL_MOL, HARTREE_TO_KJ_MOL

SIDES: Tuple[str, str] = ("reactant", "product")

#: Display unit -> multiplier from hartree.
ENERGY_UNITS: Dict[str, float] = {
    "kcal/mol": HARTREE_TO_KCAL_MOL,
    "kJ/mol": HARTREE_TO_KJ_MOL,
    "eV": HARTREE_TO_EV,
}

#: Thermochemistry of two results counts as "the same temperature" within
#: this many kelvin, and "the same pressure" within this many atm.
TEMPERATURE_MATCH_K = 0.01
PRESSURE_MATCH_ATM = 1e-4

#: Largest coefficient accepted (a guard against a typo, not chemistry).
MAX_COEFFICIENT = 100

_FORMULA_TOKEN = re.compile(r"([A-Z][a-z]?)(\d*)")


def convert_energy(value_hartree: float, unit: str) -> float:
    """*value_hartree* in *unit* (one of :data:`ENERGY_UNITS`)."""
    try:
        factor = ENERGY_UNITS[unit]
    except KeyError as exc:
        raise ValueError(
            f"unknown energy unit {unit!r}; use one of {sorted(ENERGY_UNITS)}"
        ) from exc
    return float(value_hartree) * factor


def _finite(x: Any) -> Optional[float]:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _norm_symbol(sym: str) -> str:
    s = str(sym).strip()
    return s[:1].upper() + s[1:].lower()


def elements_from_formula(formula: str) -> List[str]:
    """Atom symbols (one per atom) from a plain formula such as ``C2H6O``.

    Charges, parentheses and anything that is not ``Element[count]`` are
    ignored; an unparseable formula gives an empty list.
    """
    atoms: List[str] = []
    for sym, count in _FORMULA_TOKEN.findall(str(formula or "")):
        atoms.extend([sym] * (int(count) if count else 1))
    return atoms


@dataclass(frozen=True)
class Species:
    """The numbers one saved result contributes to a reaction."""

    label: str
    formula: str
    method: str
    basis: str
    elements: Tuple[str, ...]
    energy_hartree: Optional[float]
    charge: Optional[int] = None
    multiplicity: Optional[int] = None
    H_hartree: Optional[float] = None
    G_hartree: Optional[float] = None
    temperature_k: Optional[float] = None
    pressure_atm: Optional[float] = None
    solvent: Optional[str] = None
    calc_type: str = ""
    #: False when the saved result says its SCF, optimization or
    #: coupled-cluster step did not converge; None when it does not say.
    converged: Optional[bool] = None
    #: Imaginary frequencies of a Frequency result; None for other results.
    n_imaginary: Optional[int] = None

    @property
    def has_thermo(self) -> bool:
        return self.H_hartree is not None and self.G_hartree is not None


@dataclass(frozen=True)
class Term:
    """One species with its coefficient and side of the arrow."""

    species: Species
    coefficient: int
    side: str


def _saved_elements(data: Mapping[str, Any]) -> List[str]:
    geom = data.get("geometry")
    if isinstance(geom, Mapping) and geom.get("atoms"):
        return [_norm_symbol(a) for a in geom["atoms"]]
    mol = (data.get("spectra") or {}).get("molecule")
    if isinstance(mol, Mapping) and mol.get("atoms"):
        return [_norm_symbol(a) for a in mol["atoms"]]
    if data.get("atom_symbols"):
        return [_norm_symbol(a) for a in data["atom_symbols"]]
    return elements_from_formula(str(data.get("formula") or ""))


def _saved_charge_mult(data: Mapping[str, Any]) -> Tuple[Optional[int], Optional[int]]:
    for block in (data.get("geometry"), (data.get("spectra") or {}).get("molecule")):
        if isinstance(block, Mapping) and block.get("atoms"):
            try:
                return int(block.get("charge", 0)), int(block.get("multiplicity", 1))
            except (TypeError, ValueError):
                return None, None
    return None, None


def _saved_converged(data: Mapping[str, Any]) -> Optional[bool]:
    """False if the result records any step that did not converge."""
    flags = [data.get("converged"), data.get("cc_converged")]
    if any(f is False for f in flags):
        return False
    return True if data.get("converged") is True else None


def _saved_n_imaginary(data: Mapping[str, Any]) -> Optional[int]:
    """Imaginary modes (stored as negative cm-1) of a Frequency result."""
    if str(data.get("calc_type") or "") != "frequency":
        return None
    freqs = ((data.get("spectra") or {}).get("ir") or {}).get("frequencies_cm1")
    if not isinstance(freqs, (list, tuple)) or not freqs:
        return None
    count = 0
    for f in freqs:
        value = _finite(f)
        if value is not None and value < 0:
            count += 1
    return count


def species_from_saved(data: Mapping[str, Any], *, label: str = "") -> Species:
    """A :class:`Species` from a loaded ``result.json`` dict."""
    formula = str(data.get("formula") or "?")
    method = str(data.get("method") or "?")
    basis = str(data.get("basis") or "?")
    thermo = ((data.get("spectra") or {}).get("ir") or {}).get("thermo") or {}
    charge, mult = _saved_charge_mult(data)
    return Species(
        label=label or f"{formula} {method}/{basis}",
        formula=formula,
        method=method,
        basis=basis,
        elements=tuple(_saved_elements(data)),
        energy_hartree=_finite(data.get("energy_hartree")),
        charge=charge,
        multiplicity=mult,
        H_hartree=_finite(thermo.get("H_hartree")),
        G_hartree=_finite(thermo.get("G_hartree")),
        temperature_k=_finite(thermo.get("temperature_k")),
        # Older saved thermo blocks have no pressure; they were computed at
        # the fixed 1 atm of freq_calc at the time.
        pressure_atm=(
            _finite(thermo.get("pressure_atm", 1.0))
            if thermo.get("H_hartree")
            else None
        ),
        solvent=(str(data["solvent"]) if data.get("solvent") else None),
        calc_type=str(data.get("calc_type") or ""),
        converged=_saved_converged(data),
        n_imaginary=_saved_n_imaginary(data),
    )


@dataclass
class ReactionResult:
    """ΔE / ΔH / ΔG of a reaction, or the reasons there is no number."""

    terms: List[Term]
    reactant_counts: Dict[str, int] = field(default_factory=dict)
    product_counts: Dict[str, int] = field(default_factory=dict)
    delta_e_hartree: Optional[float] = None
    delta_h_hartree: Optional[float] = None
    delta_g_hartree: Optional[float] = None
    temperature_k: Optional[float] = None
    pressure_atm: Optional[float] = None
    #: Why ΔH/ΔG are absent ("" when they are reported).
    thermo_note: str = ""
    #: Reasons the reaction gets no number at all (unbalanced, ...).
    errors: List[str] = field(default_factory=list)
    #: Reported alongside the numbers (method/basis/solvent/charge mismatch).
    warnings: List[str] = field(default_factory=list)

    @property
    def balanced(self) -> bool:
        return self.reactant_counts == self.product_counts

    @property
    def ok(self) -> bool:
        return not self.errors and self.delta_e_hartree is not None

    def equation(self) -> str:
        """``"2 H2 + O2 → 2 H2O"`` (labels are the species' formulas)."""
        return reaction_equation(self.terms)


def _side_text(terms: Sequence[Term], side: str) -> str:
    parts = []
    for t in terms:
        if t.side != side:
            continue
        coef = "" if t.coefficient == 1 else f"{t.coefficient} "
        parts.append(f"{coef}{t.species.formula}")
    return " + ".join(parts) if parts else "∅"


def reaction_equation(terms: Sequence[Term]) -> str:
    return f"{_side_text(terms, 'reactant')} → {_side_text(terms, 'product')}"


def element_counts(terms: Sequence[Term], side: str) -> Dict[str, int]:
    """Total atoms of each element on *side* (coefficients applied)."""
    total: Counter = Counter()
    for t in terms:
        if t.side == side:
            for sym in t.species.elements:
                total[_norm_symbol(sym)] += int(t.coefficient)
    return dict(sorted(total.items()))


def _weighted_sum(terms: Sequence[Term], attr: str) -> float:
    total = 0.0
    for t in terms:
        value = getattr(t.species, attr)
        sign = 1.0 if t.side == "product" else -1.0
        total += sign * int(t.coefficient) * float(value)
    return total


def _distinct(values: Sequence[str]) -> List[str]:
    seen: List[str] = []
    for v in values:
        if v not in seen:
            seen.append(v)
    return seen


def _check_terms(terms: Sequence[Term]) -> List[str]:
    errors: List[str] = []
    for t in terms:
        if t.side not in SIDES:
            errors.append(f"{t.species.label}: side must be reactant or product.")
        c = t.coefficient
        if isinstance(c, bool) or not isinstance(c, int) or c < 1:
            errors.append(
                f"{t.species.label}: the coefficient must be a whole number ≥ 1 "
                f"(got {c!r})."
            )
        elif c > MAX_COEFFICIENT:
            errors.append(
                f"{t.species.label}: coefficient {c} is larger than "
                f"{MAX_COEFFICIENT}."
            )
    if not any(t.side == "reactant" for t in terms):
        errors.append("Add at least one reactant.")
    if not any(t.side == "product" for t in terms):
        errors.append("Add at least one product.")
    no_atoms = [t.species.label for t in terms if not t.species.elements]
    if no_atoms:
        errors.append(
            "No atom list is saved for: " + ", ".join(no_atoms) + ", so the "
            "reaction cannot be checked for balance."
        )
    return errors


def _consistency_warnings(terms: Sequence[Term]) -> List[str]:
    warnings: List[str] = []
    levels = _distinct([f"{t.species.method}/{t.species.basis}" for t in terms])
    if len(levels) > 1:
        warnings.append(
            "The results use different methods or basis sets ("
            + ", ".join(levels)
            + "). Reaction energies are only meaningful when every species "
            "is computed at the same level of theory."
        )
    solvents = _distinct([t.species.solvent or "gas phase" for t in terms])
    if len(solvents) > 1:
        warnings.append(
            "The results are not all in the same environment ("
            + ", ".join(solvents)
            + ")."
        )
    charges = [t.species.charge for t in terms]
    if all(c is not None for c in charges):
        q_r = sum(
            int(t.coefficient) * int(t.species.charge or 0)
            for t in terms
            if t.side == "reactant"
        )
        q_p = sum(
            int(t.coefficient) * int(t.species.charge or 0)
            for t in terms
            if t.side == "product"
        )
        if q_r != q_p:
            warnings.append(
                f"Total charge does not balance: reactants {q_r:+d}, "
                f"products {q_p:+d}."
            )
    non_minimum = [
        t.species.label
        for t in terms
        if t.species.calc_type in ("transition_state", "irc", "pes_scan")
    ]
    if non_minimum:
        warnings.append(
            "Not a minimum-energy structure (transition state, scan or "
            "path result): " + ", ".join(non_minimum) + "."
        )
    unconverged = [t.species.label for t in terms if t.species.converged is False]
    if unconverged:
        warnings.append(
            "Did not converge: "
            + ", ".join(unconverged)
            + ". An unconverged energy is not reliable, so neither is this "
            "reaction energy. Rerun those calculations first."
        )
    imaginary = [
        f"{t.species.label} ({t.species.n_imaginary})"
        for t in terms
        if t.species.n_imaginary
    ]
    if imaginary:
        warnings.append(
            "Imaginary frequencies, so not a minimum-energy structure: "
            + ", ".join(imaginary)
            + ". ΔH and ΔG from such a result are not meaningful; optimize "
            "the geometry and rerun the Frequency calculation."
        )
    return warnings


def _thermo(terms: Sequence[Term], result: ReactionResult) -> None:
    missing = [t.species.label for t in terms if not t.species.has_thermo]
    if missing:
        result.thermo_note = (
            "ΔH and ΔG need frequency thermochemistry for every species; "
            "missing for: " + ", ".join(missing) + ". Run a Frequency "
            "calculation on each optimized structure."
        )
        return
    temps = [float(t.species.temperature_k or 0.0) for t in terms]
    press = [float(t.species.pressure_atm or 1.0) for t in terms]
    if (max(temps) - min(temps) > TEMPERATURE_MATCH_K) or (
        max(press) - min(press) > PRESSURE_MATCH_ATM
    ):
        conds = ", ".join(
            f"{t.species.label} at {tk:g} K / {p:g} atm"
            for t, tk, p in zip(terms, temps, press)
        )
        result.thermo_note = (
            "ΔH and ΔG need every species at the same temperature and "
            f"pressure: {conds}."
        )
        return
    result.temperature_k = temps[0]
    result.pressure_atm = press[0]
    result.delta_h_hartree = _weighted_sum(terms, "H_hartree")
    result.delta_g_hartree = _weighted_sum(terms, "G_hartree")


def compute_reaction(terms: Sequence[Term]) -> ReactionResult:
    """ΔE (and ΔH, ΔG when possible) for *terms*.

    Never raises for bad input: refusals go to ``errors`` (and then no
    energy is reported), advisories to ``warnings``.
    """
    terms = list(terms)
    result = ReactionResult(terms=terms)
    result.errors.extend(_check_terms(terms))
    if result.errors:
        return result
    result.reactant_counts = element_counts(terms, "reactant")
    result.product_counts = element_counts(terms, "product")
    if not result.balanced:
        result.errors.append(
            "The atoms do not balance, so no reaction energy is reported. "
            f"Reactants: {format_counts(result.reactant_counts)}; "
            f"products: {format_counts(result.product_counts)}."
        )
        return result
    no_energy = [t.species.label for t in terms if t.species.energy_hartree is None]
    if no_energy:
        result.errors.append(
            "No total energy is saved for: " + ", ".join(no_energy) + "."
        )
        return result
    result.warnings.extend(_consistency_warnings(terms))
    result.delta_e_hartree = _weighted_sum(terms, "energy_hartree")
    _thermo(terms, result)
    return result


def format_counts(counts: Mapping[str, int]) -> str:
    """``{"C": 1, "H": 4}`` → ``"C 1, H 4"`` (``"none"`` when empty)."""
    return ", ".join(f"{k} {v}" for k, v in counts.items()) or "none"
