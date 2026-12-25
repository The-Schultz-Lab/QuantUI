"""SCF stability analysis and broken-symmetry starting guesses.

A converged SCF is a stationary point of the energy, not necessarily a
minimum. Two checks answer "is there a lower solution nearby?":

* **Internal** stability: within the same kind of wavefunction (RHF→RHF,
  UHF→UHF, RKS→RKS, …). An internal instability means the SCF converged to a
  saddle point; following the unstable direction and re-converging gives a
  lower-energy solution of the same kind, which then replaces the result.
* **External** stability, restricted closed-shell only: RHF→UHF (RKS→UKS).
  An instability here means letting α and β electrons have different spatial
  orbitals (spin polarization) lowers the energy — the classic case is a
  stretched bond. The restricted result is kept, because that is what was
  asked for, and the lower unrestricted energy and its ⟨S²⟩ are reported so a
  student can decide to rerun with UHF/UKS.

PySCF supplies the stability analysis itself (``mf.stability``); this module
follows instabilities, builds the unrestricted solution for an external one,
and turns the outcome into a short, plain-language verdict.

A **broken-symmetry** starting guess is the usual way to reach an
antiferromagnetically coupled (low-spin) state of a system with unpaired
electrons on separate centres: converge the high-spin state, swap the α and β
densities on the chosen atoms, and use that as the starting density of the
low-spin unrestricted calculation.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from typing import IO, Any, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

HARTREE_TO_KCAL = 627.509474
# Follow an internal instability at most this many times; real cases settle
# in one or two steps.
MAX_FOLLOW = 3
# An energy change below this (Eh) after following means the "instability"
# was numerical noise, not a lower solution.
_MIN_LOWERING = 1e-7


@dataclass
class StabilityResult:
    """Outcome of :func:`check_stability` (stored in ``result.json``)."""

    checked: bool
    variant: str = ""
    internal_stable: Optional[bool] = None
    # None when the external check does not apply (already unrestricted, or
    # restricted open shell).
    external_stable: Optional[bool] = None
    followed_steps: int = 0
    energy_before_hartree: Optional[float] = None
    energy_after_hartree: Optional[float] = None
    unrestricted_energy_hartree: Optional[float] = None
    unrestricted_spin_square: Optional[float] = None
    message: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _variant(mf: Any) -> str:
    from pyscf import dft, scf

    if isinstance(mf, dft.uks.UKS):
        return "UKS"
    if isinstance(mf, dft.rks.RKS):
        return "RKS"
    if isinstance(mf, scf.uhf.UHF):
        return "UHF"
    if isinstance(mf, scf.rohf.ROHF):
        return "ROHF"
    return "RHF"


def _write(stream: Optional[IO[str]], text: str) -> None:
    if stream is None:
        return
    try:
        stream.write(text + "\n")
    except Exception:  # noqa: BLE001 — a closed log stream must not stop the run
        pass


def _kcal(delta_hartree: float) -> str:
    return f"{delta_hartree * HARTREE_TO_KCAL:.2f} kcal/mol"


def _stability(mf: Any, external: bool) -> Tuple[Any, Any, bool, Optional[bool]]:
    """``mf.stability`` with a consistent 4-tuple result."""
    out = mf.stability(internal=True, external=external, return_status=True)
    mo_i, mo_e, stable_i, stable_e = out
    return mo_i, mo_e, bool(stable_i), (bool(stable_e) if external else None)


def check_stability(
    mf: Any,
    *,
    follow: bool = True,
    rescue: bool = True,
    stream: Optional[IO[str]] = None,
) -> Tuple[Any, StabilityResult]:
    """Check a converged SCF for internal (and external) instabilities.

    Returns ``(mf, result)``: *mf* is the same object, re-converged to the
    lower solution when an internal instability was followed.
    """
    from .scf_robust import run_scf_with_rescue

    if not bool(getattr(mf, "converged", False)):
        return mf, StabilityResult(
            checked=False,
            message="Stability not checked: the SCF did not converge.",
        )
    variant = _variant(mf)
    restricted_closed = variant in ("RHF", "RKS")
    e_before = float(mf.e_tot)
    res = StabilityResult(checked=True, variant=variant, energy_before_hartree=e_before)
    _write(stream, "\nChecking SCF stability…")
    try:
        mo_i, mo_e, st_i, st_e = _stability(mf, external=restricted_closed)
        steps = 0
        while not st_i and follow and steps < MAX_FOLLOW:
            e_old = float(mf.e_tot)
            dm = mf.make_rdm1(mo_i, mf.mo_occ)
            run_scf_with_rescue(mf, dm0=dm, rescue=rescue, stream=stream)
            steps += 1
            _write(
                stream,
                f"  internal instability followed (step {steps}): "
                f"E = {float(mf.e_tot):.8f} Eh",
            )
            if e_old - float(mf.e_tot) < _MIN_LOWERING:
                st_i = True  # no real lowering: treat as stable
                break
            mo_i, mo_e, st_i, st_e = _stability(mf, external=restricted_closed)
        res.internal_stable = st_i
        res.external_stable = st_e
        res.followed_steps = steps
        res.energy_after_hartree = float(mf.e_tot)
        if restricted_closed and st_e is False:
            _unrestricted_solution(mf, mo_e, res, rescue=rescue, stream=stream)
    except Exception as exc:  # noqa: BLE001 — the analysis is an add-on
        logger.warning("SCF stability analysis failed: %s", exc)
        res.checked = False
        res.message = f"Stability check could not run ({exc})."
        return mf, res
    res.message = _verdict(res)
    _write(stream, "  " + res.message)
    return mf, res


def _unrestricted_solution(
    mf: Any,
    mo_e: Any,
    res: StabilityResult,
    *,
    rescue: bool,
    stream: Optional[IO[str]],
) -> None:
    """Converge the unrestricted solution an external instability points to."""
    import numpy as np

    from .scf_robust import run_scf_with_rescue

    try:
        # ``to_uhf`` on a Kohn-Sham object returns plain Hartree-Fock (the
        # functional is dropped), so DFT must go through ``to_uks``:
        # otherwise a HF energy is compared with the DFT one.
        if res.variant == "RKS":
            mf_u = mf.to_uks() if hasattr(mf, "to_uks") else None
        else:
            mf_u = mf.to_uhf() if hasattr(mf, "to_uhf") else None
        if mf_u is None:
            return
        occ = (np.asarray(mf.mo_occ) > 0).astype(float)
        dm = mf_u.make_rdm1(mo_e, (occ, occ))
        run_scf_with_rescue(mf_u, dm0=dm, rescue=rescue, stream=stream)
        # The SCF can slide back to the restricted solution from that start
        # (seen with DFT). That point is then an internally unstable
        # unrestricted solution, so follow it the same way as above.
        for _ in range(MAX_FOLLOW):
            if not bool(getattr(mf_u, "converged", False)):
                break
            mo_i, _mo_e, st_i, _st_e = _stability(mf_u, external=False)
            if st_i:
                break
            e_old = float(mf_u.e_tot)
            dm = mf_u.make_rdm1(mo_i, mf_u.mo_occ)
            run_scf_with_rescue(mf_u, dm0=dm, rescue=rescue, stream=stream)
            if e_old - float(mf_u.e_tot) < _MIN_LOWERING:
                break
        if (
            bool(getattr(mf_u, "converged", False))
            and float(mf_u.e_tot) < float(mf.e_tot) - _MIN_LOWERING
        ):
            res.unrestricted_energy_hartree = float(mf_u.e_tot)
            res.unrestricted_spin_square = float(mf_u.spin_square()[0])
        else:
            # The suggested direction did not lead anywhere lower.
            res.external_stable = True
    except Exception as exc:  # noqa: BLE001 — report what we have
        logger.warning("Following the external instability failed: %s", exc)


def _verdict(res: StabilityResult) -> str:
    kind = res.variant
    unres = {"RHF": "UHF", "RKS": "UKS"}.get(kind, "unrestricted")
    parts: List[str] = []
    if res.followed_steps and res.energy_before_hartree is not None:
        drop = res.energy_before_hartree - float(res.energy_after_hartree or 0.0)
        parts.append(
            f"The first {kind} solution was unstable; following the instability "
            f"found a lower {kind} solution ({_kcal(drop)} lower), which is the "
            "result reported."
        )
    elif res.internal_stable:
        parts.append(f"Stable: no lower {kind} solution nearby.")
    else:
        parts.append(f"Unstable: a lower {kind} solution exists but was not reached.")
    if res.unrestricted_energy_hartree is not None:
        drop = float(res.energy_after_hartree or 0.0) - res.unrestricted_energy_hartree
        s2 = res.unrestricted_spin_square
        parts.append(
            f"A spin-polarized {unres} solution lies {_kcal(drop)} lower"
            + (f" (⟨S²⟩ = {s2:.3f})" if s2 is not None else "")
            + f"; rerun with {unres} to use it."
        )
    elif res.external_stable:
        parts.append(f"No lower {unres} (spin-polarized) solution.")
    return " ".join(parts)


# ---------------------------------------------------------------------------
# Broken-symmetry starting guess
# ---------------------------------------------------------------------------


def parse_flip_atoms(text: str, n_atoms: int) -> List[int]:
    """1-based, comma/space-separated atom numbers → sorted 0-based indices."""
    out = set()
    for tok in str(text).replace(",", " ").split():
        try:
            i = int(tok)
        except ValueError as exc:
            raise ValueError(f"{tok!r} is not an atom number") from exc
        if not 1 <= i <= n_atoms:
            raise ValueError(f"atom {i} is out of range (1–{n_atoms})")
        out.add(i - 1)
    if not out:
        raise ValueError("list at least one atom whose spin should be flipped")
    return sorted(out)


def broken_symmetry_density(mf_high_spin: Any, flip_atoms: Sequence[int]) -> Any:
    """Swap α and β densities on *flip_atoms* of a converged high-spin UHF/UKS.

    Returns a ``(2, nao, nao)`` density to start the low-spin calculation.
    Only the diagonal (on-atom) blocks of the flipped atoms are swapped; the
    SCF rebuilds the rest.
    """
    import numpy as np

    dm = np.array(mf_high_spin.make_rdm1(), copy=True)
    if dm.ndim != 3:
        raise ValueError("a broken-symmetry guess needs an unrestricted density")
    mol = mf_high_spin.mol
    slices = mol.aoslice_by_atom()
    for ia in flip_atoms:
        p0, p1 = int(slices[ia][2]), int(slices[ia][3])
        a = dm[0, p0:p1, p0:p1].copy()
        dm[0, p0:p1, p0:p1] = dm[1, p0:p1, p0:p1]
        dm[1, p0:p1, p0:p1] = a
    return dm


__all__ = [
    "MAX_FOLLOW",
    "StabilityResult",
    "broken_symmetry_density",
    "check_stability",
    "parse_flip_atoms",
]
