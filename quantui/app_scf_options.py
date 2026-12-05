"""Single-point SCF options on the Calculate tab: stability check and a
broken-symmetry start (see :mod:`quantui.scf_stability`).

Built once (persistent widgets on the app) and shown in the calc-type options
area for Single Point only.
"""

from __future__ import annotations

from typing import Any, Dict

import ipywidgets as widgets

from . import theme as _theme

_STAB_HELP = (
    "After the SCF converges, look for a lower-energy solution nearby. A "
    "lower solution of the same kind replaces the result; for a closed-shell "
    "RHF/RKS run it also checks whether letting α and β electrons separate "
    "(UHF/UKS) would lower the energy, and reports by how much."
)
_BS_HELP = (
    "For two or more unpaired-electron centres coupled antiferromagnetically: "
    "QuantUI first converges the high-spin state, then flips the spin on the "
    "atoms you list and starts the requested (lower-spin) calculation from "
    "there. Runs unrestricted (UHF/UKS) even for a singlet."
)


def build_scf_options(app: Any, *, layout_fn: Any) -> None:
    """Create the persistent SCF-option widgets on *app*."""
    app._stab_cb = widgets.Checkbox(
        value=False,
        description="Check SCF stability (follow to a lower solution)",
        indent=False,
        layout=layout_fn(width="auto"),
        tooltip=_STAB_HELP,
    )
    app._bs_cb = widgets.Checkbox(
        value=False,
        description="Broken-symmetry start",
        indent=False,
        layout=layout_fn(width="auto"),
        tooltip=_BS_HELP,
    )
    app._bs_atoms_txt = widgets.Text(
        value="",
        placeholder="e.g. 2, 5",
        description="Flip spin on atoms:",
        style={"description_width": "initial"},
        layout=layout_fn(width="260px"),
    )
    app._bs_mult_si = widgets.BoundedIntText(
        value=3,
        min=2,
        max=21,
        description="High-spin multiplicity:",
        style={"description_width": "initial"},
        layout=layout_fn(width="220px"),
    )
    app._bs_hint = widgets.HTML(
        f'<span style="color:{_theme.css.TEXT_SECONDARY};font-size:12px">'
        f"{_BS_HELP} Atom numbers as shown in the viewer (1-based).</span>"
    )
    app._bs_detail = widgets.VBox(
        [
            widgets.HBox(
                [app._bs_atoms_txt, app._bs_mult_si],
                layout=layout_fn(gap="8px", flex_wrap="wrap"),
            ),
            app._bs_hint,
        ],
        layout=layout_fn(display="none", margin="0 0 0 22px"),
    )

    def _toggle(change: Any) -> None:
        app._bs_detail.layout.display = "" if change["new"] else "none"

    safe = getattr(app, "_safe_cb", lambda f: f)
    app._bs_cb.observe(safe(_toggle), names="value")
    app._scf_options_box = widgets.VBox(
        [app._stab_cb, app._bs_cb, app._bs_detail],
        layout=layout_fn(margin="2px 0 4px 0"),
    )


def scf_run_options(app: Any, n_atoms: int) -> Dict[str, Any]:
    """Engine/worker ``options`` for the current SCF-option widgets.

    Raises ``ValueError`` with a student-readable message for a bad atom list.
    """
    from .scf_stability import parse_flip_atoms

    opts: Dict[str, Any] = {}
    if getattr(app, "_stab_cb", None) is not None and app._stab_cb.value:
        opts["stability_check"] = True
    if getattr(app, "_bs_cb", None) is not None and app._bs_cb.value:
        flip = parse_flip_atoms(app._bs_atoms_txt.value, n_atoms)
        opts["broken_symmetry"] = {
            "flip_atoms": flip,
            "high_spin_multiplicity": int(app._bs_mult_si.value),
        }
    return opts
