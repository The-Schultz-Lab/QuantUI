"""Runflow helpers used by QuantUIApp."""

from __future__ import annotations

import html
import json
import logging
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

import ipywidgets as widgets
from IPython.display import HTML, Javascript, display

from quantui import theme as _theme
from quantui.app_builders import TS_PRODUCT_XYZ, mol_input_children

logger = logging.getLogger(__name__)

_METAL_FIX_BASIS = "def2-SVP"


def _calc_type_badge(calc_type: str) -> str:
    return {
        "single_point": "SP",
        "geometry_opt": "GeoOpt",
        "transition_state": "TS",
        "irc": "IRC",
        "frequency": "Freq",
        "tddft": "UV-Vis",
        "nmr": "NMR",
        "pes_scan": "PES",
        "reorganization_energy": "Reorg",
        "crystal": "Crystal",
    }.get(calc_type, calc_type or "Unknown")


def _write_run_header(app: Any) -> None:
    """Write the full run header to the live log — synchronously, atomically.

    Bug fix (2026-07-18): the header used to be written two ways, both
    unreliable in Voilà — a provisional line via ``clear_output()`` +
    ``append_stdout()`` (the non-atomic combo ``_set_html_output`` exists to
    avoid) and the structured banner via ``append_stdout`` from the *background*
    ``_do_run`` thread (a bg-thread ``.outputs`` mutation, which this app
    marshals through the io_loop everywhere else). For a large molecule the long
    gap before the first optimizer/SCF step exposed the race: the pre-step-1
    stream (both headers) was dropped and the log jumped straight to ``BFGS: 0``.

    Fix: build the whole banner and assign it in a single atomic
    ``run_output.outputs = (…)`` on the main thread (the click handler). No
    ``clear_output``, no bg-thread write, no intermediate empty state.
    ``get_system_info()`` is ``lru_cache``d (warmed at startup) so this stays
    instant. Later PySCF / optimizer output appends onto this header as before.
    """
    mol = getattr(app, "_molecule", None)
    if mol is None:
        # Nothing will run; just clear the previous log atomically.
        _set_run_output(app, ())
        return
    try:
        from quantui.log_utils import format_log_header

        calc_type = _CALC_TYPE_KEYS.get(app.calc_type_dd.value, "single_point")
        try:
            _n_atoms = len(mol.atoms)
        except Exception:
            _n_atoms = None
        _solvent = app.solvent_dd.value if app.solvent_cb.value else None
        try:
            _out_dir = str(app._get_results_dir())
        except Exception:
            _out_dir = None
        # Density fitting is applied iff the setting is on and the method isn't a
        # post-HF one (session_calc never fits those references). Mirror that so
        # the banner states what the run will actually do.
        try:
            _df_on = bool(
                app._user_settings.compute.density_fit
            ) and app.method_dd.value.upper() not in ("MP2", "CCSD", "CCSD(T)")
            if app._user_settings.compute.quantum_engine == "pyfock":
                _df_on = True
        except Exception:
            _df_on = False
        try:
            from quantui.engines import resolve_engine

            _engine_caps = resolve_engine(
                app._user_settings.compute.quantum_engine
            ).capabilities()
            _engine_name = f"{_engine_caps.display_name} {_engine_caps.version}".strip()
        except Exception:
            _engine_name = "PySCF"
        banner = format_log_header(
            formula=mol.get_formula(),
            method=app.method_dd.value,
            basis=app.basis_dd.value,
            calc_type=calc_type,
            n_atoms=_n_atoms,
            multiplicity=int(app.mult_si.value),
            solvent=_solvent,
            output_dir=_out_dir,
            density_fit=_df_on,
            engine=_engine_name,
        )
    except Exception:
        # Fallback: a minimal one-liner still beats a blank window.
        try:
            banner = (
                f"▶ Starting {app.calc_type_dd.value} — {mol.get_formula()} · "
                f"{app.method_dd.value}/{app.basis_dd.value} …\n"
            )
        except Exception:
            banner = "▶ Starting calculation …\n"
    _set_run_output(
        app,
        ({"output_type": "stream", "name": "stdout", "text": banner},),
    )


def show_completion_banner(app: Any, label: str, warnings: Any = ()) -> None:
    """Show the "Calculation complete" banner under Run.

    With a serious warning (non-stationary geometry, unconverged solver, ...)
    it reads "Completed with warnings" in amber and names the first warning,
    instead of a green tick next to a result whose numbers are not usable
    (UX-2). *label* is plain text (escaped here).
    """
    from quantui.app_builders import completion_status_html
    from quantui.log_utils import SEVERITY_WARN

    serious = [w for w in warnings or () if w.severity == SEVERITY_WARN]
    app._completion_status_html.value = completion_status_html(warned=bool(serious))
    app._completion_mol_lbl.value = (
        f'<span style="color:{_theme.css.TEXT_STRONG};font-size:13px;font-weight:500">'
        f"{html.escape(str(label))}</span>"
    )
    app._go_results_btn.button_style = "warning" if serious else "success"
    banner = app._completion_banner
    if serious:
        banner.add_class("is-warning")
        more = (
            f" (+{len(serious) - 1} more on the Results tab)"
            if len(serious) > 1
            else " See the Results tab."
        )
        app._completion_note_html.value = (
            f'<span style="font-size:12px;color:{_theme.css.TEXT_BODY}">'
            f"{html.escape(serious[0].text)}{html.escape(more)}</span>"
        )
        app._completion_note_html.layout.display = ""
    else:
        banner.remove_class("is-warning")
        app._completion_note_html.value = ""
        app._completion_note_html.layout.display = "none"
    banner.layout.display = ""


def _fmt_seconds(seconds: float) -> str:
    """``"54.2 s"`` under a minute, else ``"3:05"`` (m:ss) / ``"1:03:22"``."""
    if seconds < 60:
        return f"{max(0.0, seconds):.1f} s"
    from quantui.log_utils import format_elapsed

    return format_elapsed(float(seconds))


def run_summary_html(
    *,
    status: str,
    label: str,
    result: Any = None,
    warnings: Any = (),
    elapsed_s: Optional[float] = None,
    detail: str = "",
) -> str:
    """The short summary shown first in the run log after a run (UX-5).

    *status* is ``"done"``, ``"failed"`` or ``"cancelled"``; *label* names the
    calculation ("H2O  RHF/STO-3G · Frequency"). For a finished run the key
    numbers and the plain-language warnings follow; *detail* is the error
    message of a failed run. The full log stays one click away.
    """
    from quantui.log_utils import SEVERITY_WARN

    c = _theme.css
    serious = [w for w in warnings or () if w.severity == SEVERITY_WARN]
    notes = [w for w in warnings or () if w.severity != SEVERITY_WARN]
    if status == "failed":
        head, color = "&#10007; Calculation failed", c.ACCENT_ERROR
    elif status == "cancelled":
        head, color = "&#9632; Calculation cancelled — nothing was saved", c.TEXT_BODY
    elif serious:
        head, color = "&#9888; Completed with warnings", c.ACCENT_WARNING
    else:
        head, color = "&#10003; Calculation complete", c.ACCENT_SUCCESS
    parts = [
        f'<div style="font-size:14px;font-weight:600;color:{color};margin:0 0 4px">'
        f"{head}"
        + (
            f' <span style="font-weight:500;color:{c.TEXT_STRONG}">— '
            f"{html.escape(label)}</span>"
            if label
            else ""
        )
        + "</div>"
    ]
    rows: list = []
    if result is not None and status == "done":
        energy = getattr(result, "energy_hartree", None)
        if isinstance(energy, (int, float)):
            rows.append(
                ("Energy", f"{energy:.8f} Ha ({energy * 27.211386245988:.4f} eV)")
            )
        gap = getattr(result, "homo_lumo_gap_ev", None)
        if isinstance(gap, (int, float)):
            rows.append(("HOMO–LUMO gap", f"{gap:.4f} eV"))
        n_steps = getattr(result, "n_steps", None)
        if isinstance(n_steps, int):
            rows.append(("Optimization steps", str(n_steps)))
        try:
            n_imag = int(result.n_imaginary_modes())
        except (AttributeError, TypeError, ValueError):
            n_imag = None
        if n_imag is not None:
            rows.append(("Imaginary modes", str(n_imag)))
        converged = getattr(result, "converged", None)
        if converged is not None:
            rows.append(("Converged", "Yes" if converged else "No"))
    if elapsed_s is not None:
        rows.append(("Time", _fmt_seconds(elapsed_s)))
    if rows:
        parts.append(
            '<table style="font-size:13px;border-collapse:collapse;margin:2px 0 4px">'
            + "".join(
                f'<tr><td style="padding:1px 16px 1px 0;color:{c.TEXT_LABEL}">{k}</td>'
                f'<td style="color:{c.TEXT_BODY}">{html.escape(v)}</td></tr>'
                for k, v in rows
            )
            + "</table>"
        )
    if detail:
        parts.append(
            f'<div style="font-size:13px;color:{c.TEXT_BODY};white-space:pre-wrap;'
            f'word-break:break-word;margin:2px 0 4px">{html.escape(detail)}</div>'
        )
    items = [
        f'<li style="color:{c.ACCENT_WARNING}"><span style="color:{c.TEXT_BODY}">'
        f"{html.escape(w.text)}</span></li>"
        for w in serious
    ] + [
        f'<li style="color:{c.TEXT_SUBTLE}"><span style="color:{c.TEXT_SECONDARY}">'
        f"{html.escape(w.text)}</span></li>"
        for w in notes[:5]
    ]
    if items:
        parts.append(
            '<ul style="margin:4px 0;padding-left:18px;font-size:13px">'
            + "".join(items)
            + "</ul>"
        )
    parts.append(
        f'<div style="font-size:12px;color:{c.TEXT_SECONDARY};margin-top:4px">'
        + (
            "Details are in the full log below."
            if status != "done"
            else "The full calculation output is below (Show full log) and is "
            "saved with the result."
        )
        + "</div>"
    )
    return (
        f'<div class="quantui-run-summary" style="border:1px solid {c.BORDER};'
        f'border-radius:4px;padding:8px 12px">' + "".join(parts) + "</div>"
    )


def show_run_summary(app: Any, **kwargs: Any) -> None:
    """Put the after-run summary in front of the run log (best effort)."""
    show = getattr(getattr(app, "run_output", None), "show_summary", None)
    if show is None:
        return
    try:
        show(run_summary_html(**kwargs))
    except (AttributeError, TypeError, ValueError) as exc:
        logger.warning("run summary failed: %s", exc)


def _set_run_output(app: Any, outputs: tuple) -> None:
    """Atomically set ``run_output.outputs`` (fallback to clear_output)."""
    try:
        app.run_output.outputs = outputs
    except Exception:
        try:
            app.run_output.clear_output()
            for o in outputs:
                app.run_output.append_stdout(o.get("text", ""))
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Instant Run feedback (UI/UX review 2026-12-05, UX-34)
# ---------------------------------------------------------------------------

RUN_STARTING_LABEL = "Starting…"
RUN_RUNNING_LABEL = "Running…"
RUN_BUSY_ICON = "spinner spin"  # fa-spinner fa-spin
RUN_BUSY_CLASS = "quantui-run-busy"


def _set_run_button_busy(app: Any, label: str) -> None:
    """Run button: disabled, spinner, *label*; remembers its idle look."""
    btn = getattr(app, "run_btn", None)
    if btn is None:
        return
    if getattr(app, "_run_btn_idle", None) is None:
        app._run_btn_idle = (btn.description, btn.icon)
    btn.disabled = True
    btn.description = label
    btn.icon = RUN_BUSY_ICON
    btn.add_class(RUN_BUSY_CLASS)


def clear_run_busy(app: Any) -> None:
    """Give the Run button back its idle label and icon."""
    btn = getattr(app, "run_btn", None)
    idle = getattr(app, "_run_btn_idle", None)
    was_starting = bool(getattr(app, "_run_starting", False))
    app._run_starting = False
    app._run_btn_idle = None
    if btn is not None:
        if idle is not None:
            btn.description, btn.icon = idle
        btn.remove_class(RUN_BUSY_CLASS)
    if was_starting:
        _refresh_job_status(app)


def _refresh_job_status(app: Any) -> None:
    from quantui.app_workspace import refresh_status

    try:
        refresh_status(app)
    except (AttributeError, TypeError, ValueError) as exc:
        logger.debug("job status refresh failed: %s", exc)


def mark_run_starting(app: Any) -> None:
    """The moment Run is clicked: busy button, "Starting…" everywhere.

    Before any validation, clearing or PySCF output, so the click is
    acknowledged at once: the button turns into a disabled spinner, the run
    status, the header chip and the footer say "Starting…", and the live
    region announces it. :func:`mark_run_running` (worker) or
    :func:`cancel_run_starting` (the run did not start) take over.
    """
    btn = getattr(app, "run_btn", None)
    app._run_btn_prior_disabled = bool(getattr(btn, "disabled", False))
    app._run_starting = True
    _set_run_button_busy(app, RUN_STARTING_LABEL)
    try:
        app.run_status.value = RUN_STARTING_LABEL
    except AttributeError:
        pass
    _refresh_job_status(app)


def mark_run_running(app: Any) -> None:
    """The run is under way: the normal running states take over."""
    was_starting = bool(getattr(app, "_run_starting", False))
    app._run_starting = False
    _set_run_button_busy(app, RUN_RUNNING_LABEL)
    if was_starting:
        _refresh_job_status(app)


def cancel_run_starting(app: Any) -> None:
    """The run did not start (a validation message, say): Run comes back."""
    if not getattr(app, "_run_starting", False):
        return
    prior = bool(getattr(app, "_run_btn_prior_disabled", False))
    clear_run_busy(app)
    btn = getattr(app, "run_btn", None)
    if btn is not None and not getattr(app, "_calc_running", False):
        btn.disabled = prior


def on_run_button_disabled_changed(app: Any, change: Dict[str, Any]) -> None:
    """Run re-enabled (the run ended, however it ended): drop the busy look."""
    if not (change or {}).get("new"):
        clear_run_busy(app)


def on_run_clicked(app: Any, btn: Any) -> None:
    """Acknowledge the click at once, then validate and start the run."""
    # One run at a time. The button is disabled while a run is in flight,
    # but a double-click (or a click queued before the disable reached the
    # browser) still lands here; two runs would share the cancel flag, the
    # live log and the checkpoint directory (audit APP-4).
    if getattr(app, "_calc_running", False):
        return
    # Calibration and a run must not overlap: they share the CPU, so each
    # would distort the other's timings, which calibration exists to record
    # (audit APP-13).
    if getattr(app, "_cal_running", False):
        try:
            app.run_status.value = (
                "Calibration is running — wait for it to finish (or Stop it), "
                "then Run."
            )
        except Exception:  # noqa: BLE001 — status label is best-effort
            pass
        return
    mark_run_starting(app)
    started = False
    try:
        started = _start_run(app)
    finally:
        if not started:
            cancel_run_starting(app)


def _start_run(app: Any) -> bool:
    """Validate, reset the result panes and start the run; True if started."""
    # Pre-run guard: catch a basis with no parameters for an
    # element (e.g. 6-31G on Pt) or a charge/multiplicity inconsistent with the
    # electron count, and explain it here — on the main thread, before anything
    # is cleared — instead of letting PySCF raise a cryptic error deep in the
    # background calc thread.
    mol = getattr(app, "_molecule", None)
    if mol is not None:
        try:
            from quantui.inorganic_guards import preflight_messages

            problems = preflight_messages(
                mol.atoms,
                mol.get_electron_count(),
                app.basis_dd.value,
                int(app.mult_si.value),
            )
        except Exception:  # noqa: BLE001 — a guard failure must not block a run
            problems = []
        if problems:
            body = "\n\n".join(f"  • {p}" for p in problems)
            _set_run_output(
                app,
                (
                    {
                        "output_type": "stream",
                        "name": "stdout",
                        "text": (
                            "⚠  This calculation was not started — please fix "
                            "the following first:\n\n" + body + "\n"
                        ),
                    },
                ),
            )
            try:
                app.run_status.value = "Adjust the settings above, then Run again."
            except Exception:  # noqa: BLE001 — status label is best-effort
                pass
            # If the blocker is purely the basis (def2-SVP would clear it),
            # offer a one-click switch rather than making the student hunt the
            # dropdown. Only reveal it when def2-SVP actually resolves coverage.
            _update_basis_fix_button(app, mol)
            return False
        _hide_basis_fix_button(app)

    if mol is not None and app.calc_type_dd.value == "PES Scan":
        pes_problems = validate_pes_scan_before_run(app)
        if pes_problems:
            body = "\n\n".join(f"  • {p}" for p in pes_problems)
            _set_run_output(
                app,
                (
                    {
                        "output_type": "stream",
                        "name": "stdout",
                        "text": (
                            "⚠  PES scan was not started — please fix "
                            "the scan settings first:\n\n" + body + "\n"
                        ),
                    },
                ),
            )
            try:
                app.run_status.value = (
                    "Adjust the PES scan settings above, then Run again."
                )
            except Exception:  # noqa: BLE001 — status label is best-effort
                pass
            return False

    if mol is not None and app.calc_type_dd.value == "NMR Shielding":
        # Open-shell references and meta-GGA functionals cannot run the GIAO
        # step; say so here instead of failing after the SCF (audit SCF-3).
        try:
            from quantui.nmr_calc import nmr_unsupported_reason

            nmr_reason = nmr_unsupported_reason(
                app.method_dd.value, int(app.mult_si.value)
            )
        except Exception:  # noqa: BLE001 — a guard failure must not block a run
            nmr_reason = ""
        if nmr_reason:
            _set_run_output(
                app,
                (
                    {
                        "output_type": "stream",
                        "name": "stdout",
                        "text": (
                            "⚠  NMR shielding was not started:\n\n"
                            f"  • {nmr_reason}\n"
                        ),
                    },
                ),
            )
            try:
                app.run_status.value = (
                    "Adjust the method or multiplicity, then Run again."
                )
            except Exception:  # noqa: BLE001 — status label is best-effort
                pass
            return False

    # Write the header FIRST (atomic, main thread) — this also clears the
    # previous run's log via the single ``outputs`` assignment.
    _write_run_header(app)
    app.result_output.clear_output()
    app.result_viz_output.clear_output()
    app._analysis_mol_output.clear_output()
    # The workspace viewer shows the input until this run's result lands.
    from quantui.app_workspace import show_input_preview

    show_input_preview(app, force=True)
    app._viz_label.layout.display = "none"
    app._viz_label.value = ""
    app._deactivate_all_ana_panels()
    app._clear_output_widget(app._pes_plot_html)
    app._result_dir_label.value = ""
    app._result_dir_label.layout.display = "none"
    app._result_log_accordion.layout.display = "none"
    app._result_log_accordion.selected_index = None
    app._result_log_output.clear_output()
    app._completion_banner.layout.display = "none"
    app._to_analysis_btn.layout.display = "none"
    app._analysis_empty_html.layout.display = "none"

    from quantui.app_slurm import submit_slurm_run, use_slurm_execution

    if use_slurm_execution(app):
        submit_slurm_run(app)
        if not getattr(app, "_calc_running", False):
            return False  # refused before submitting; the reason is shown
        mark_run_running(app)
        return True

    # Claim the run on this (main) thread, before the worker starts: the
    # worker used to set the flag itself, leaving a window for a second run.
    app._begin_run_lock()
    from quantui.app_builders import refresh_results_empty_state

    # The card was just cleared: "A calculation is running…" until it lands.
    refresh_results_empty_state(app, has_card=False)
    threading.Thread(target=app._run_in_thread, daemon=True).start()
    return True


_FREQ_PREOPT_DESC_DEFAULT = "Geometry optimization before calculation (QM, slower)"
_PES_PREOPT_DESC = "Pre-optimize starting geometry before scan (recommended)"

# Calc types whose "Geometry optimization before calculation" box starts
# ticked. Frequency: harmonic frequencies and thermochemistry are only
# meaningful at a stationary point, and library/pasted geometries are not
# minima at the chosen level (DEC-035 item 1, amending DEC-026). The run skips
# the optimization when the geometry already comes from one at the same level
# (see quantui.preopt_skip).
PREOPT_ON_BY_DEFAULT = frozenset({"Frequency"})


def _remember_preopt_choice(app: Any, calc_type: Any) -> None:
    """Store the pre-opt tick the user left on *calc_type* before switching.

    Not stored while the box is hidden or locked by a seed geometry: then the
    value is the app's, not the user's choice.
    """
    cb = getattr(app, "_freq_preopt_cb", None)
    if cb is None or not calc_type:
        return
    if bool(getattr(cb, "disabled", False)) or cb.layout.display == "none":
        return
    choices = getattr(app, "_preopt_choice", None)
    if not isinstance(choices, dict):
        choices = {}
        app._preopt_choice = choices
    choices[str(calc_type)] = bool(cb.value)


def preopt_default_for(app: Any, calc_type: str) -> bool:
    """The pre-opt tick for *calc_type*: the user's last choice, else the default."""
    choices = getattr(app, "_preopt_choice", None)
    if isinstance(choices, dict) and calc_type in choices:
        return bool(choices[calc_type])
    return calc_type in PREOPT_ON_BY_DEFAULT


def _hide_basis_fix_button(app: Any) -> None:
    try:
        app.basis_fix_btn.layout.display = "none"
    except Exception:  # noqa: BLE001 — the button is a UI convenience only
        pass


def _update_basis_fix_button(app: Any, mol: Any) -> None:
    """Show the one-click fix only when def2-SVP would resolve basis coverage.

    A charge/multiplicity problem (which def2-SVP can't fix) must not trigger it,
    so this checks the current basis genuinely lacks an element *and* def2-SVP
    covers them all.
    """
    try:
        from quantui.inorganic_guards import check_basis_coverage

        current_bad = check_basis_coverage(mol.atoms, app.basis_dd.value) is not None
        def2_ok = check_basis_coverage(mol.atoms, _METAL_FIX_BASIS) is None
    except Exception:  # noqa: BLE001 — never let the convenience button block a run
        current_bad = def2_ok = False
    if current_bad and def2_ok:
        try:
            app.basis_fix_btn.layout.display = ""
        except Exception:  # noqa: BLE001
            pass
    else:
        _hide_basis_fix_button(app)


def _spin_small(text: str, color: str = _theme.css.TEXT_LABEL) -> str:
    return f'<span style="font-size:12.5px;color:{color}">{text}</span>'


def on_spin_suggest(app: Any, btn: Any = None) -> None:
    """Compute a spin-multiplicity suggestion and render it.

    Suggests only — the Apply buttons (wired to on_spin_apply) do the setting.
    A refusal (e.g. non-d8 square-planar) or bad input is shown as a flag, not a
    crash.
    """
    from quantui.spin_presets import suggest_spin_states

    for b in app.spin_apply_btns:
        b.layout.display = "none"
    app._spin_suggested_mults = []

    try:
        s = suggest_spin_states(
            app.spin_metal_dd.value,
            int(app.spin_ox_si.value),
            app.spin_geom_dd.value,
        )
    except ValueError as exc:
        app.spin_helper_output.value = _spin_small(
            f"⚠ {html.escape(str(exc))}", _theme.css.ACCENT_WARNING
        )
        return

    lines = [_spin_small(s.explanation)]
    for c in s.caveats:
        lines.append(_spin_small(f"⚠ {c}", _theme.css.ACCENT_WARNING))
    app.spin_helper_output.value = "<br>".join(lines)

    # Arm one Apply button per candidate spin state, labelled with the state.
    app._spin_suggested_mults = [st.multiplicity for st in s.states]
    for i, st in enumerate(s.states):
        tag = f" ({st.label})" if st.label else ""
        app.spin_apply_btns[i].description = (
            f"Apply multiplicity {st.multiplicity}{tag}"
        )
        app.spin_apply_btns[i].layout.display = ""


def on_spin_apply(app: Any, index: int) -> None:
    """Set the multiplicity field from a suggested spin state."""
    mults = getattr(app, "_spin_suggested_mults", [])
    if index >= len(mults):
        return
    mult = mults[index]
    try:
        app.mult_si.value = mult
    except Exception:  # noqa: BLE001 — out-of-range guard is best-effort
        return
    app.spin_helper_output.value = _spin_small(
        f"Multiplicity set to {mult}. Remember to set the charge from your "
        "complex — it isn't inferred.",
        _theme.css.ACCENT_SUCCESS,
    )


def _atoms_from_active_geometry(app: Any) -> list[str]:
    """Return atom symbols from the loaded molecule or the XYZ textarea."""
    from quantui.molecule import parse_xyz_input

    mol = getattr(app, "_molecule", None)
    if mol is not None and getattr(mol, "atoms", None):
        return list(mol.atoms)
    text = getattr(app, "xyz_area", None)
    raw = text.value.strip() if text is not None else ""
    if raw:
        atoms, _coords = parse_xyz_input(raw)
        return atoms
    raise ValueError("Load a molecule or enter coordinates in the XYZ tab first.")


def on_charge_mult_suggest(app: Any, btn: Any = None) -> None:
    """Suggest neutral charge + parity-compatible multiplicity (never auto-sets)."""
    from quantui.xyz_input import suggest_charge_multiplicity_from_atoms

    app._charge_mult_suggestion = None
    app.charge_mult_apply_btn.layout.display = "none"

    try:
        atoms = _atoms_from_active_geometry(app)
        suggestion = suggest_charge_multiplicity_from_atoms(atoms, assume_charge=0)
    except Exception as exc:
        app.charge_mult_suggest_output.value = _spin_small(
            f"⚠ {html.escape(str(exc))}", _theme.css.ACCENT_WARNING
        )
        return

    app._charge_mult_suggestion = suggestion
    lines = [
        _spin_small(
            f"Suggested: charge {suggestion.charge}, "
            f"multiplicity {suggestion.multiplicity}."
        ),
        _spin_small(suggestion.explanation),
    ]
    current_charge = int(app.charge_si.value)
    if current_charge != suggestion.charge:
        from quantui.molecule import suggest_multiplicity

        alt_mult = suggest_multiplicity(atoms, current_charge)
        lines.append(
            _spin_small(
                f"Your charge field is {current_charge}; at that charge, "
                f"multiplicity {alt_mult} would be parity-compatible "
                "(Apply still sets neutral charge 0)."
            )
        )
    for caveat in suggestion.caveats:
        lines.append(_spin_small(f"⚠ {caveat}", _theme.css.ACCENT_WARNING))
    app.charge_mult_suggest_output.value = "<br>".join(lines)
    app.charge_mult_apply_btn.description = (
        f"Apply charge {suggestion.charge}, mult {suggestion.multiplicity}"
    )
    app.charge_mult_apply_btn.layout.display = ""


def on_charge_mult_apply(app: Any, btn: Any = None) -> None:
    """Apply the last charge/multiplicity suggestion to the widgets and molecule."""
    suggestion = getattr(app, "_charge_mult_suggestion", None)
    if suggestion is None:
        return
    app.charge_si.value = suggestion.charge
    app.mult_si.value = suggestion.multiplicity
    if (
        suggestion.multiplicity > 1
        and app.method_dd.value == "RHF"
        and "UHF" in app.method_dd.options  # a course preset may omit it
    ):
        app.method_dd.value = "UHF"
    if getattr(app, "_molecule", None) is not None:
        app._molecule.charge = suggestion.charge
        app._molecule.multiplicity = suggestion.multiplicity
    app.charge_mult_suggest_output.value = _spin_small(
        f"Applied charge {suggestion.charge} and multiplicity "
        f"{suggestion.multiplicity}. Re-check before running.",
        _theme.css.ACCENT_SUCCESS,
    )
    app.charge_mult_apply_btn.layout.display = "none"
    app._charge_mult_suggestion = None
    try:
        app._update_notes()
    except Exception:
        pass


def on_basis_fix(app: Any, btn: Any = None) -> None:
    """One-click fix: set the basis to def2-SVP and hide the button."""
    try:
        app.basis_dd.value = _METAL_FIX_BASIS
    except Exception:  # noqa: BLE001 — a stale option list must not raise
        return
    _hide_basis_fix_button(app)
    try:
        app.run_status.value = (
            f"Basis set to {_METAL_FIX_BASIS} (covers metals) — press Run again."
        )
    except Exception:  # noqa: BLE001 — status label is best-effort
        pass


# A calc type whose runner ignores the solvent must not offer
# the checkbox (it used to be a silent no-op for Frequency/UV-Vis/NMR/PES).
#
# Full PCM support (session_calc.apply_pcm everywhere):
# - "Single Point".
# - "Geometry Opt": every optimization step's SCF + gradient is solvated.
# - "Frequency": reference SCF, PCM Hessian and IR displacement SCFs
#   (Raman is skipped in solvent).
# - "UV-Vis (TD-DFT)": solvated ground state, non-equilibrium excitations.
# "Reorganization Energy" keeps its documented approximation: gas-phase
# optimizations, solvated single points (reorganization_energy.py).
# NMR Shielding and PES Scan stay gas-phase only.
# The set itself (_SOLVENT_SUPPORTED_CALC_TYPES) is derived below, after
# _CALC_TYPE_KEYS, from the batch worker's batch_input.SOLVENT_CALC_TYPES.

_SOLVENT_LABELS = {
    "Reorganization Energy": (
        "Implicit solvent (PCM) — gas-phase optimization, "
        "solvated final single point"
    ),
    "Frequency": "Implicit solvent (PCM) — Raman is not computed in solvent",
    "UV-Vis (TD-DFT)": "Implicit solvent (PCM) — non-equilibrium excitations",
    "Transition State": "Implicit solvent (PCM) — search and frequency check",
    "IRC": "Implicit solvent (PCM) — every step of the path",
}


def frozen_atom_indices(app: Any) -> list:
    """0-based frozen-atom indices from the Freeze atoms field ([] if empty).

    Raises ValueError with a readable message for a malformed list or an
    atom number beyond the loaded molecule.
    """
    text = str(getattr(getattr(app, "frozen_atoms_txt", None), "value", "") or "")
    if not text.strip():
        return []
    from quantui.structure_edit import parse_atom_list

    mol = getattr(app, "_molecule", None)
    try:
        return parse_atom_list(text, len(mol.atoms) if mol is not None else None)
    except ValueError as exc:
        raise ValueError(f"Freeze atoms: {exc}") from exc


def _update_solvent_control_for_calc_type(app: Any, ct: str) -> None:
    """Disable the solvent checkbox for calc types that would silently
    ignore it, so a checked box can never mean "no effect"."""
    try:
        cb = app.solvent_cb
    except AttributeError:
        return
    if ct in _SOLVENT_SUPPORTED_CALC_TYPES:
        cb.disabled = False
        # Label any approximation explicitly rather than letting
        # a checked box imply more than the run does.
        cb.description = _SOLVENT_LABELS.get(ct, "Implicit solvent (PCM)")
    else:
        cb.value = False  # also hides solvent_dd via on_solvent_cb_changed
        cb.disabled = True
        cb.description = f"Implicit solvent (PCM) — not supported for {ct}"


def _apply_engine_limits(app: Any, ct: str) -> None:
    """Switch off what the chosen engine cannot do, for calc type *ct*.

    Runs after the calc-type defaults, every time, so the controls end up the
    same whether the engine or the calculation type was picked first (the
    limits used to be set only when the engine changed, and the next
    calc-type switch undid them).

    ``app._alt_engine_name`` is the display name of a non-PySCF engine
    (PyFock, Psi4, xTB), or ``None``. Those engines have no implicit solvent.
    The optimization before a Frequency run goes through the engine seam for
    Psi4 and xTB (``app._alt_engine_preopt``), so that box stays as the calc
    type set it; before any other calc type it would be PySCF's optimizer,
    which these engines do not use.
    """
    name = getattr(app, "_alt_engine_name", None)
    if not name:
        return
    app.solvent_cb.value = False
    app.solvent_cb.disabled = True
    app.solvent_cb.description = f"Implicit solvent — unavailable in {name}"
    if ct == "Frequency" and getattr(app, "_alt_engine_preopt", False):
        return
    app._freq_preopt_cb.value = False
    app._freq_preopt_cb.disabled = True
    app._freq_preopt_cb.layout.display = "none"


def _close_transient_extra_opts(app: Any, old_children: Any) -> None:
    """Close the wrapper widgets a previous calc-type switch built.

    ``on_calc_type_changed`` builds fresh HBox/HTML wrappers (and their
    Layout/Style models) around the app's persistent widgets on every switch.
    Without this, each switch leaked those models into the kernel.  Persistent
    widgets (attributes of *app*, or still shown) are never closed.
    """
    keep = {id(c) for c in app.calc_extra_opts.children}
    keep.update(id(v) for v in vars(app).values() if isinstance(v, widgets.Widget))

    def _close(w: Any) -> None:
        if id(w) in keep or not isinstance(w, widgets.Widget):
            return
        keep.add(id(w))
        for child in getattr(w, "children", None) or ():
            _close(child)
        for sub in (getattr(w, "layout", None), getattr(w, "style", None)):
            if isinstance(sub, widgets.Widget) and id(sub) not in keep:
                sub.close()
        w.close()

    for w in old_children:
        _close(w)


def on_calc_type_changed(app: Any, change: Any, *, layout_fn: Any) -> None:
    """Update extra options panel based on selected calculation type."""
    ct = change["new"]
    _old_extra_children = tuple(app.calc_extra_opts.children)

    _update_solvent_control_for_calc_type(app, ct)

    from quantui.freq_calc import is_freq_mode_seed

    if (
        is_freq_mode_seed(getattr(app._seed_dd, "value", "") or "")
        and ct != "Frequency"
    ):
        app._seed_dd.value = ""

    # The "geometry optimization before this calc" checkbox is meaningful
    # for all workflows except Geometry Opt itself (which IS the geom-opt
    # workflow). This was previously called "pre-optimisation"; the
    # underlying operation is a full DFT geom-opt — distinct from the
    # LJ classical pre-opt in quantui/preopt.py.
    # Reorganization Energy runs its own neutral + ion optimizations, so the
    # standalone "geometry optimization before this calc" checkbox is
    # meaningless there too (as with Geometry Opt itself).
    # A transition-state search must NOT be pre-minimized: that would walk
    # away from the barrier it is meant to find.
    # PES Scan relabels this checkbox; every other type uses the default label.
    # Set it here for all types — restoring it only on the way out of PES
    # missed PES -> Reorg -> ... -> Frequency.
    app._freq_preopt_cb.description = (
        _PES_PREOPT_DESC if ct == "PES Scan" else _FREQ_PREOPT_DESC_DEFAULT
    )
    # One checkbox serves every calc type, so its tick is remembered per type
    # (Frequency defaults to ticked, DEC-035 item 1; the rest to unticked).
    _remember_preopt_choice(app, change.get("old", ct))
    if ct in ("Geometry Opt", "Reorganization Energy", "Transition State", "IRC"):
        app._freq_preopt_cb.value = False
        app._freq_preopt_cb.layout.display = "none"
    elif ct in ("Frequency", "UV-Vis (TD-DFT)"):
        app._freq_preopt_cb.layout.display = ""
        app._freq_preopt_cb.value = preopt_default_for(app, ct)
        # The seed dropdown is shared across all three seed-consuming calc
        # types, so it can carry a value in from whichever of these
        # two was active before. Re-evaluate .disabled here rather than trust
        # whatever it was left at — otherwise switching Frequency (seeded) ->
        # UV-Vis carries a stale disabled=True even if UV-Vis's own seed slot
        # is empty, and switching either -> Single Point and back left the
        # checkbox permanently disabled with no way to clear it (pre-existing
        # bug, fixed here as a side effect of the consolidation).
        _gate_preopt_for_seed(app, app._seed_dd.value or "")
    else:
        app._freq_preopt_cb.layout.display = ""
        app._freq_preopt_cb.disabled = False
        app._freq_preopt_cb.value = preopt_default_for(app, ct)

    if ct == "Geometry Opt":
        app._refresh_geo_seed_options()
        app.calc_extra_opts.children = [
            widgets.HBox(
                [app.fmax_fi, app.max_steps_si],
                layout=layout_fn(gap="8px"),
            ),
            widgets.HBox(
                [app.frozen_atoms_txt, app.keep_symmetry_cb],
                layout=layout_fn(align_items="center", gap="12px", flex_wrap="wrap"),
            ),
            widgets.HBox(
                [app._geo_seed_dd, app._geo_seed_refresh_btn],
                layout=layout_fn(align_items="center", gap="6px", width="100%"),
            ),
            app._geo_seed_note,
        ]
    elif ct == "Frequency":
        app._refresh_freq_seed_options()
        app.calc_extra_opts.children = [
            widgets.HBox(
                [app._freq_seed_dd, app._freq_seed_refresh_btn],
                layout=layout_fn(align_items="center", gap="6px", width="100%"),
            ),
            app._freq_perturb_box,
            app._freq_seed_note,
            widgets.HBox(
                [app._freq_sigma_si, app._freq_sigma_note],
                layout=layout_fn(align_items="center", gap="8px"),
            ),
        ]
        _update_freq_perturb_seed_ui(app, app._seed_dd.value or "")
    elif ct == "UV-Vis (TD-DFT)":
        app._refresh_tddft_seed_options()
        app.calc_extra_opts.children = [
            app.nstates_si,
            widgets.HBox(
                [app._tddft_seed_dd, app._tddft_seed_refresh_btn],
                layout=layout_fn(align_items="center", gap="6px", width="100%"),
            ),
            app._tddft_seed_note,
            widgets.HTML(
                f'<span style="color:{_theme.css.ACCENT_WARNING};font-size:12px">⚠ Requires a DFT '
                "functional (e.g. B3LYP, PBE0). RHF/UHF will run TDHF/RPA "
                "instead.</span>"
            ),
        ]
    elif ct == "NMR Shielding":
        app._refresh_freq_seed_options()
        app.calc_extra_opts.children = [
            widgets.HBox(
                [app._freq_seed_dd, app._freq_seed_refresh_btn],
                layout=layout_fn(align_items="center", gap="6px", width="100%"),
            ),
            app._freq_seed_note,
            app._nmr_j_cb,
            widgets.HTML(
                f'<span style="color:{_theme.css.ACCENT_WARNING};font-size:12px">'
                "⚠ Recommended: B3LYP/6-31G* or better. "
                "STO-3G and 3-21G give qualitative results only. "
                "Start from an optimised geometry for best accuracy.</span>"
            ),
        ]
    elif ct == "Transition State":
        refresh_ts_product_options(app)
        app.calc_extra_opts.children = [
            widgets.HBox(
                [app._ts_fmax_fi, app.max_steps_si],
                layout=layout_fn(gap="8px"),
            ),
            app._ts_note,
            widgets.HBox(
                [app._ts_product_dd, app._ts_product_refresh_btn],
                layout=layout_fn(align_items="center", gap="6px", width="100%"),
            ),
            app._ts_product_xyz,
            app._ts_n_images_si,
            app._ts_product_note,
        ]
        update_ts_product_ui(app)
    elif ct == "IRC":
        app._refresh_geo_seed_options()
        app.calc_extra_opts.children = [
            widgets.HBox(
                [app._seed_dd, app._seed_refresh_btn],
                layout=layout_fn(align_items="center", gap="6px", width="100%"),
            ),
            app.max_steps_si,
            app._irc_note,
        ]
    elif ct == "Reorganization Energy":
        # The neutral and ion legs are real geometry optimizations and the run
        # uses these two fields, so they are shown here too (they
        # were read while hidden, carrying over whatever was last set on
        # Geometry Opt / PES Scan).
        app.calc_extra_opts.children = [
            app._reorg_mode_dd,
            widgets.HBox(
                [app.fmax_fi, app.max_steps_si],
                layout=layout_fn(gap="8px"),
            ),
            app._reorg_note,
        ]
    elif ct == "PES Scan":
        app._freq_preopt_cb.layout.display = ""
        app._freq_preopt_cb.disabled = False
        refresh_pes_scan_widgets(app, suggest_range=True, reset_atoms=True)
        refresh_pes_seed_options(app)
        app.calc_extra_opts.children = [
            widgets.HBox(
                [app._scan_type_dd, app._scan_help_btn],
                layout=layout_fn(margin="0 0 4px 0", align_items="center"),
            ),
            app._scan_preopt_note,
            widgets.HBox(
                [app._scan_seed_dd, app._scan_seed_refresh_btn],
                layout=layout_fn(align_items="center", gap="6px", width="100%"),
            ),
            app._scan_atom_list_html,
            app._scan_plotly_note,
            widgets.HBox(
                [app._scan_atom1, app._scan_atom2],
                layout=layout_fn(gap="4px"),
            ),
            app._scan_atom34_box,
            widgets.HBox(
                [app._scan_pick_readout, app._scan_pick_clear_btn],
                layout=layout_fn(gap="6px", align_items="center"),
            ),
            # The coordinate summary repeated the atom dropdowns; the "± around
            # current" range tool now sits in a closed section, with Suggest
            # range beside Start/Stop.
            app._scan_current_value_html,
            widgets.HBox(
                [
                    app._scan_start,
                    app._scan_stop,
                    app._scan_unit_lbl,  # unit of Start/Stop, not of Points
                    app._scan_steps,
                    app._scan_grid_dd,
                    app._scan_suggest_btn,
                ],
                layout=layout_fn(gap="4px", align_items="center", flex_wrap="wrap"),
            ),
            _scan_more_range_options(app, layout_fn),
            app._scan_2d_cb,
            app._scan2_box,
            widgets.HBox(
                [app.fmax_fi, app.max_steps_si],
                layout=layout_fn(gap="8px"),
            ),
            app._scan_pick_inbox,
            app._scan_pick_bridge,
        ]
    elif ct == "Single Point" and getattr(app, "_scf_options_box", None) is not None:
        app.calc_extra_opts.children = [app._scf_options_box]
    else:
        app.calc_extra_opts.children = []
    _apply_engine_limits(app, ct)
    _close_transient_extra_opts(app, _old_extra_children)

    # Both the runtime estimate and the resume offer are per-calc-type, and
    # neither was being refreshed here — so switching type left a Frequency
    # estimate sitting above a Single Point run, and could leave a resume
    # offer describing a calculation the user had already moved away from.
    # Both are keyed off the same observers, so one refresh covers them.
    try:
        from quantui import calc_log as _calc_log_mod

        update_estimate(app, calc_log_mod=_calc_log_mod)
    except Exception:  # noqa: BLE001 — a stale hint must not break the tab
        pass

    # PES Scan overlays 1-based atom indices on the Calculate-tab viewer (or
    # puts the workspace viewer in its scan pick mode, app_pick_mode).
    old_ct = change.get("old")
    if ct == "PES Scan" and old_ct != "PES Scan":
        from quantui.app_pick_mode import tool_entered

        tool_entered(app)
    if ct == "PES Scan" or old_ct == "PES Scan":
        try:
            app._refresh_calc_mol_viewer()
        except Exception:  # noqa: BLE001 — viewer refresh must not break the tab
            pass


def update_scan_widgets(app: Any, _change: Any = None) -> None:
    """Show/hide atom inputs, unit label, and range hints based on scan type."""
    from quantui.pes_scan_ui import adapt_atoms_for_scan_type_change

    st = app._scan_type_dd.value
    if (
        _change is not None
        and _change.get("owner") is app._scan_type_dd
        and _change.get("name") == "value"
    ):
        _sync_scan_around_margin_ui(app, st)
        mol = getattr(app, "_molecule", None)
        old = _change.get("old") or "Bond"
        if mol is not None and mol.atoms:
            nums = _selected_scan_atoms(app)
            adapted = adapt_atoms_for_scan_type_change(old, st, nums, len(mol.atoms))
            app._scan_atom1.value = adapted[0]
            app._scan_atom2.value = adapted[1]
            if st in ("Angle", "Dihedral"):
                app._scan_atom3.value = adapted[2]
            if st == "Dihedral":
                app._scan_atom4.value = adapted[3]
            apply_suggested_scan_range(app)
        app._scan_pick_buffer = []

    if st == "Bond":
        app._scan_atom34_box.layout.display = "none"
        app._scan_grid_dd.layout.display = ""
        app._scan_unit_lbl.value = (
            f'<span style="font-size:12px;color:{_theme.css.TEXT_SECONDARY}">Å</span>'
        )
        app._scan_start.step = 0.1
        app._scan_stop.step = 0.1
    elif st == "Angle":
        app._scan_atom4.layout.display = "none"
        app._scan_atom3.layout.display = ""
        app._scan_atom34_box.layout.display = ""
        app._scan_grid_dd.layout.display = "none"
        if app._scan_grid_dd.value != "linear":
            app._scan_grid_dd.value = "linear"
        app._scan_unit_lbl.value = (
            f'<span style="font-size:12px;color:{_theme.css.TEXT_SECONDARY}">°</span>'
        )
        app._scan_start.step = 1.0
        app._scan_stop.step = 1.0
    else:  # Dihedral
        app._scan_atom3.layout.display = ""
        app._scan_atom4.layout.display = ""
        app._scan_atom34_box.layout.display = ""
        app._scan_grid_dd.layout.display = "none"
        if app._scan_grid_dd.value != "linear":
            app._scan_grid_dd.value = "linear"
        app._scan_unit_lbl.value = (
            f'<span style="font-size:12px;color:{_theme.css.TEXT_SECONDARY}">°</span>'
        )
        app._scan_start.step = 5.0
        app._scan_stop.step = 5.0
    _update_scan_coord_summary(app)
    try:
        from quantui.app_pes_pick import push_scan_highlight

        push_scan_highlight(app, [n - 1 for n in _selected_scan_atoms(app)])
    except Exception:  # noqa: BLE001 — highlight is best-effort
        pass


def _scan_atom_widgets(app: Any) -> list:
    return [app._scan_atom1, app._scan_atom2, app._scan_atom3, app._scan_atom4]


def _selected_scan_atoms(app: Any) -> list[int]:
    st = app._scan_type_dd.value.lower()
    nums = [
        int(app._scan_atom1.value),
        int(app._scan_atom2.value),
    ]
    if st in ("angle", "dihedral"):
        nums.append(int(app._scan_atom3.value))
    if st == "dihedral":
        nums.append(int(app._scan_atom4.value))
    return nums


def _update_scan_coord_summary(app: Any) -> None:
    from quantui.pes_scan_ui import (
        format_current_coordinate_html,
        format_scan_atom_summary,
    )

    mol = getattr(app, "_molecule", None)
    atoms = _selected_scan_atoms(app)
    summary = format_scan_atom_summary(mol, app._scan_type_dd.value, atoms)
    app._scan_coord_summary.value = (
        f'<span style="font-size:12px;color:{_theme.css.TEXT_SECONDARY}">'
        f"{summary}</span>"
    )
    app._scan_current_value_html.value = format_current_coordinate_html(
        mol, app._scan_type_dd.value, atoms
    )
    note = getattr(app, "_scan_plotly_note", None)
    if note is not None:
        backend = getattr(app, "_viz_backend", "auto")
        note.layout.display = "" if str(backend) == "plotlymol" else "none"


def apply_suggested_scan_range(app: Any) -> None:
    """Fill Start/Stop from the current geometry and atom selection."""
    from quantui.pes_scan_ui import suggest_scan_range

    mol = getattr(app, "_molecule", None)
    start, stop = suggest_scan_range(
        mol, app._scan_type_dd.value, _selected_scan_atoms(app)
    )
    _set_scan_range(app, start, stop)


def apply_scan_range_around_current(app: Any) -> None:
    """Fill Start/Stop in a window around the current coordinate."""
    from quantui.pes_scan_ui import scan_range_around_current

    mol = getattr(app, "_molecule", None)
    start, stop = scan_range_around_current(
        mol,
        app._scan_type_dd.value,
        _selected_scan_atoms(app),
        margin=float(app._scan_around_margin.value),
    )
    _set_scan_range(app, start, stop)


def _set_scan_range(app: Any, start: float, stop: float) -> None:
    """Write a suggested range, rounded to what a user would type.

    Suggestions are computed from the live geometry, so unrounded they showed
    as e.g. ``0.70792379``. 0.001 Å / 0.1° is finer than any scan step.
    """
    ndigits = 3 if app._scan_type_dd.value.lower() == "bond" else 1
    app._scan_start.value = round(float(start), ndigits)
    app._scan_stop.value = round(float(stop), ndigits)


def _sync_scan_around_margin_ui(app: Any, scan_type: str | None = None) -> None:
    """Update ± window default, bounds, and unit label for the scan type."""
    from quantui.pes_scan_ui import around_margin_defaults

    st = (scan_type or app._scan_type_dd.value).lower()
    default, unit = around_margin_defaults(st)
    margin_w = app._scan_around_margin
    if st == "bond":
        margin_w.min = 1.0
        margin_w.max = 100.0
        margin_w.step = 1.0
    else:
        margin_w.min = 0.1
        margin_w.max = 180.0
        margin_w.step = 1.0
    margin_w.value = float(default)
    unit_lbl = getattr(app, "_scan_around_margin_unit", None)
    if unit_lbl is not None:
        unit_lbl.value = (
            f'<span style="font-size:12px;color:{_theme.css.TEXT_SLATE}">{unit}</span>'
        )


def refresh_pes_seed_options(app: Any) -> None:
    """Populate the PES seed-geometry dropdown from saved geo opts."""
    _refresh_seed_options(app, app._scan_seed_dd)


def _scan_more_range_options(app: Any, layout_fn: Any) -> Any:
    """Closed "More range options" section holding the ± window tool."""
    acc = getattr(app, "_scan_more_range_acc", None)
    if acc is None:
        acc = widgets.Accordion(
            children=[
                widgets.HBox(
                    [
                        app._scan_around_margin,
                        app._scan_around_margin_unit,
                        app._scan_suggest_around_btn,
                    ],
                    layout=layout_fn(gap="6px", align_items="center", flex_wrap="wrap"),
                )
            ],
            layout=layout_fn(margin="4px 0"),
        )
        acc.set_title(0, "More range options (± around the current value)")
        acc.selected_index = None
        app._scan_more_range_acc = acc
    return acc


def refresh_pes_scan_widgets(
    app: Any, *, suggest_range: bool = False, reset_atoms: bool = False
) -> None:
    """Refresh atom dropdowns and the numbered-atom reference for PES Scan."""
    from quantui.pes_scan_ui import (
        atom_dropdown_options,
        atom_list_html,
        default_atom_selection,
    )

    mol = getattr(app, "_molecule", None)
    opts = atom_dropdown_options(mol)
    n_atoms = len(mol.atoms) if mol is not None else 0
    st = app._scan_type_dd.value.lower()
    defaults = default_atom_selection(n_atoms, st) if n_atoms > 0 else [1, 2, 3, 4]
    while len(defaults) < 4:
        defaults.append(defaults[-1] if defaults else 1)

    chip_bg: str | None
    chip_fg: str | None
    muted_fg: str | None
    try:
        from quantui import theme as _theme

        chip_bg = _theme.css.BG_PANEL
        chip_fg = _theme.css.TEXT_BODY
        muted_fg = _theme.css.TEXT_SLATE
    except Exception:
        chip_bg = chip_fg = muted_fg = None

    for i, w in enumerate(_scan_atom_widgets(app)):
        w.options = opts
        if n_atoms == 0:
            continue
        if reset_atoms:
            w.value = defaults[i]
        else:
            w.value = max(1, min(int(w.value), n_atoms))

    app._scan_atom_list_html.value = atom_list_html(
        mol, chip_bg=chip_bg, chip_fg=chip_fg, muted_fg=muted_fg
    )
    _sync_scan_around_margin_ui(app, st)
    update_scan_widgets(app)
    if suggest_range and n_atoms > 0:
        apply_suggested_scan_range(app)


def validate_pes_scan_before_run(app: Any) -> list[str]:
    """Pre-run validation for PES Scan; empty list means OK to proceed."""
    from quantui.app_pes2d import scan2d_enabled, validate_scan2d_before_run
    from quantui.pes_scan_ui import validate_pes_scan_inputs

    if scan2d_enabled(app):
        return validate_scan2d_before_run(app)
    return validate_pes_scan_inputs(
        getattr(app, "_molecule", None),
        app._scan_type_dd.value,
        _selected_scan_atoms(app),
        float(app._scan_start.value),
        float(app._scan_stop.value),
        int(app._scan_steps.value),
    )


# Default RMSD tolerance for the seed-geometry "same molecule" check.
# 0.1 Å is generous enough to admit slight conformational differences (e.g.
# re-importing the same SMILES, which can produce ~0.05 Å float-precision
# drift in RDKit's embedding) but tight enough to reject distinct isomers,
# whose heavy-atom positions typically differ by ≥1 Å.
_SEED_GEOMETRY_RMSD_TOLERANCE: float = 0.1


# Per-result cache of (atoms, starting_coords) parsed from trajectory.json.
# Saved geo-opt results are immutable once written, so a session-lifetime
# cache is safe. Keyed by the resolved absolute path of the result dir.
# ``None`` is cached as a sentinel for "trajectory.json missing or malformed"
# to avoid retrying parse on every dropdown refresh.
_SEED_GEOMETRY_CACHE: dict = {}


def _load_trajectory_geometry(result_dir: Any, *, frame: str = "first"):
    """Read atom list + coordinates from a geo-opt ``trajectory.json``.

    *frame* is ``"first"`` (starting geometry) or ``"last"`` (optimized).
    Returns ``(atoms, coords_ndarray)`` or ``None`` when missing/malformed.
    """
    try:
        key = str(result_dir.resolve())
    except OSError:
        key = str(result_dir)
    full_key = f"{frame}:{key}"
    if full_key in _SEED_GEOMETRY_CACHE:
        return _SEED_GEOMETRY_CACHE[full_key]

    import json as _json

    import numpy as _np

    traj_path = result_dir / "trajectory.json"
    if not traj_path.exists():
        _SEED_GEOMETRY_CACHE[full_key] = None
        return None
    try:
        data = _json.loads(traj_path.read_text())
        atoms = data.get("atoms")
        steps = data.get("steps", [])
        if not atoms or not steps:
            _SEED_GEOMETRY_CACHE[full_key] = None
            return None
        idx = 0 if frame == "first" else -1
        coords = _np.array(steps[idx]["coords"], dtype=float)
        if coords.shape != (len(atoms), 3):
            _SEED_GEOMETRY_CACHE[full_key] = None
            return None
        result = (list(atoms), coords)
        _SEED_GEOMETRY_CACHE[full_key] = result
        return result
    except Exception:
        _SEED_GEOMETRY_CACHE[full_key] = None
        return None


def _load_starting_geometry(result_dir: Any):
    """Read the starting-frame atom list + coordinates from a geo-opt result.

    Returns ``(atoms, coords_ndarray)`` where ``coords_ndarray`` has shape
    ``(N, 3)``, or ``None`` if ``trajectory.json`` is missing / malformed.
    Per-session cache avoids re-parsing on every dropdown refresh.
    """
    return _load_trajectory_geometry(result_dir, frame="first")


def _load_final_geometry(result_dir: Any):
    """Read the final optimized geometry from a geo-opt result."""
    return _load_trajectory_geometry(result_dir, frame="last")


def _geometries_match(
    atoms_a,
    coords_a,
    atoms_b,
    coords_b,
    *,
    rmsd_tol: float = _SEED_GEOMETRY_RMSD_TOLERANCE,
) -> bool:
    """Strict atom-order + RMSD-based geometry comparison.

    Returns ``True`` iff the atom symbol lists are equal in order AND the
    structures' RMSD (no rigid alignment) is at or below ``rmsd_tol`` Å.

    Design decisions for v1:
    - **Strict atom order** rather than permutation-aware. The latter requires
      O(N!) or a proper graph isomorphism solver and is rarely needed in
      practice — users almost always re-import a molecule in the same atom
      order. If atom order matters in a real-world scenario, the right fix
      is upstream (canonicalize on save) rather than per-compare permutation.
    - **No rigid alignment.** The seed-geometry semantics is "load this exact
      saved geometry to start from". A rotated copy will not match — but the
      saved result and current molecule must come from the same input order
      and similar source (e.g. the same SMILES), so rotation drift is rare.
      Alignment can be added later under the same helper if it becomes a real
      pain point.
    - **RMSD across all atoms** rather than per-atom L₂. Heavy displacements
      in one atom shouldn't swamp matches in the rest; conversely a tiny
      jiggle across all atoms is a clear "same molecule".
    """
    if list(atoms_a) != list(atoms_b):
        return False
    import numpy as _np

    coords_a = _np.asarray(coords_a, dtype=float)
    coords_b = _np.asarray(coords_b, dtype=float)
    if coords_a.shape != coords_b.shape:
        return False
    diff = coords_a - coords_b
    rmsd = float(_np.sqrt(_np.mean(_np.sum(diff * diff, axis=1))))
    return rmsd <= rmsd_tol


def _load_freq_result_geometry(result_dir: Path):
    """Return (atoms, coords) from a saved Frequency result, or None."""

    import numpy as _np

    from quantui.results_storage import load_result

    try:
        data = load_result(result_dir)
        if data.get("calc_type") != "frequency":
            return None
        mol_data = (data.get("spectra") or {}).get("molecule") or {}
        atoms = mol_data.get("atoms")
        coords = mol_data.get("coords")
        if not atoms or not coords:
            return None
        arr = _np.array(coords, dtype=float)
        if arr.shape != (len(atoms), 3):
            return None
        return list(atoms), arr
    except Exception:
        return None


# A geometry counts as "already optimized" only when it is that optimization's
# final geometry, not merely close to it: 0.1 Å (the seed-list tolerance above)
# would let an unoptimized library structure through. Saved coordinates
# round-trip through JSON (exact) or an XYZ export (5-6 decimals).
_SAME_GEOMETRY_RMSD_TOLERANCE: float = 1e-3

_OPT_CALC_LABELS = {
    "geometry_opt": "Geometry Opt",
    "transition_state": "Transition State",
    "frequency": "Frequency (optimized first)",
}


def _same_text(a: Any, b: Any) -> bool:
    return str(a or "").strip().casefold() == str(b or "").strip().casefold()


def _optimized_geometry_of(result_dir: Path, data: dict):
    """``(atoms, coords)`` an optimization in *result_dir* ended at, or None.

    Geometry Opt / Transition State: the last frame of ``trajectory.json``
    (only when the search converged). Frequency: the geometry it ran at, and
    only when it optimized first (``preopt_trajectory.json``).
    """
    ct = data.get("calc_type")
    if ct in ("geometry_opt", "transition_state"):
        if data.get("converged") is not True:
            return None
        return _load_final_geometry(result_dir)
    if ct == "frequency" and (result_dir / "preopt_trajectory.json").exists():
        geom = data.get("geometry") or {}
        atoms, coords = geom.get("atoms"), geom.get("coordinates")
        if atoms and coords:
            import numpy as _np

            arr = _np.asarray(coords, dtype=float)
            if arr.shape == (len(atoms), 3):
                return list(atoms), arr
    return None


def find_same_level_optimization(
    molecule: Any,
    *,
    method: str,
    basis: str,
    solvent: Optional[str] = None,
) -> Optional[dict]:
    """A saved QuantUI optimization that ended at *molecule*, at this level.

    "This level" is the same method, basis, charge, multiplicity and implicit
    solvent. Returns ``{"label", "timestamp", "dir"}`` for the newest match,
    or None. Used to skip the "Geometry optimization before calculation" step
    when it would only repeat an optimization already done (DEC-035 item 1).
    """
    from quantui.results_storage import list_results, load_result

    try:
        formula = molecule.get_formula()
        atoms = list(molecule.atoms)
        coords = molecule.coordinates
        charge = int(getattr(molecule, "charge", 0) or 0)
        mult = int(getattr(molecule, "multiplicity", 1) or 1)
    except (AttributeError, TypeError, ValueError):
        return None
    for d in list_results():  # newest first
        try:
            data = load_result(d)
        except (OSError, ValueError) as exc:
            logger.debug("skip %s while matching optimizations: %s", d, exc)
            continue
        if data.get("calc_type") not in _OPT_CALC_LABELS:
            continue
        if data.get("formula") != formula:
            continue
        if not (
            _same_text(data.get("method"), method)
            and _same_text(data.get("basis"), basis)
        ):
            continue
        if (data.get("solvent") or None) != (solvent or None):
            continue
        geom = data.get("geometry") or {}
        if int(geom.get("charge", charge) or 0) != charge:
            continue
        if int(geom.get("multiplicity", mult) or 1) != mult:
            continue
        final = _optimized_geometry_of(d, data)
        if final is None:
            continue
        if not _geometries_match(
            atoms,
            coords,
            final[0],
            final[1],
            rmsd_tol=_SAME_GEOMETRY_RMSD_TOLERANCE,
        ):
            continue
        return {
            "label": _OPT_CALC_LABELS[data["calc_type"]],
            "timestamp": str(data.get("timestamp", d.name)),
            "dir": d,
        }
    return None


def populate_freq_perturb_modes(app: Any, result_dir: Path) -> bool:
    """Fill the mode dropdown from a Frequency result directory."""
    from quantui.freq_calc import load_frequency_mode_seed_data

    try:
        _mol, _disps, freqs = load_frequency_mode_seed_data(result_dir)
    except Exception:
        app._freq_perturb_mode_dd.options = []
        return False

    options = []
    for i, freq_val in enumerate(freqs, start=1):
        if abs(freq_val) < 10:
            continue
        label = (
            f"Mode {i}: {freq_val:.1f} cm⁻¹"
            if freq_val >= 0
            else f"Mode {i}: {freq_val:.1f} cm⁻¹ (imaginary)"
        )
        options.append((label, i))
    if not options:
        return False
    app._freq_perturb_mode_dd.options = options
    app._freq_perturb_mode_dd.value = options[0][1]
    return True


def _update_freq_perturb_seed_ui(app: Any, path_str: str) -> None:
    from quantui.freq_calc import FREQ_SEED_PREFIX, is_freq_mode_seed

    box = app._freq_perturb_box
    if is_freq_mode_seed(path_str):
        box.layout.display = ""
        result_dir = Path(path_str[len(FREQ_SEED_PREFIX) :])
        if not populate_freq_perturb_modes(app, result_dir):
            app._seed_note.value = (
                f'<span style="font-size:12px;color:{_theme.css.ACCENT_WARNING}">'
                "⚠ Selected Frequency result has no usable normal modes."
                "</span>"
            )
    else:
        box.layout.display = "none"


def seed_with_run_charge(seed_mol: Any, base_mol: Any) -> Any:
    """*seed_mol*'s geometry with *base_mol*'s charge and multiplicity.

    A seed is a saved result's geometry, and its ``trajectory.json`` carries
    the charge and multiplicity of *that* run. The run being set up decides
    the electronic state: the classic "cation at the neutral's optimized
    geometry" must not silently recompute the neutral (audit APP-3).
    """
    from quantui.molecule import Molecule

    return Molecule(
        list(seed_mol.atoms),
        [list(map(float, c)) for c in seed_mol.coordinates],
        charge=int(base_mol.charge),
        multiplicity=int(base_mol.multiplicity),
    )


def resolve_seed_geometry(app: Any, base_mol: Any, *, log: Any | None = None) -> Any:
    """Apply seed geometry (geo-opt final frame or freq mode perturbation).

    The returned molecule keeps *base_mol*'s charge and multiplicity.
    """
    from quantui.backends.dispatch import load_seed_molecule, seed_path_from_app
    from quantui.freq_calc import (
        VIB_MODE_DISPLAY_AMPLITUDE_ANGSTROM,
        freq_mode_seed_result_dir,
        is_freq_mode_seed,
        molecule_from_freq_mode_seed,
    )

    seed_path = seed_path_from_app(app) or ""
    if not seed_path:
        return base_mol

    if is_freq_mode_seed(seed_path):
        result_dir = freq_mode_seed_result_dir(seed_path)
        mode_number = int(app._freq_perturb_mode_dd.value)
        fraction = float(app._freq_perturb_fraction.value)
        mol, meta = molecule_from_freq_mode_seed(
            result_dir,
            mode_number,
            fraction=fraction,
        )
        mol = seed_with_run_charge(mol, base_mol)
        if log is not None:
            freq_raw = meta.get("frequency_cm1")
            freq_val = float(freq_raw) if isinstance(freq_raw, (int, float)) else None
            freq_label = f"{freq_val:.1f} cm⁻¹" if freq_val is not None else "n/a"
            imag_note = " (imaginary)" if freq_val is not None and freq_val < 0 else ""
            log.write(
                f"\nMode-following seed from Frequency result: {result_dir.name}\n"
                f"  Mode {mode_number}: {freq_label}{imag_note}\n"
                f"  Displacement: {fraction:.0%} × "
                f"{VIB_MODE_DISPLAY_AMPLITUDE_ANGSTROM} Å per normalized mode vector\n\n"
            )
        return mol

    mol = seed_with_run_charge(load_seed_molecule(seed_path), base_mol)
    if log is not None:
        log.write(
            f"\nSeed geometry loaded from: {Path(seed_path).name}\n"
            f"  Formula: {mol.get_formula()}  Atoms: {len(mol.atoms)}\n\n"
        )
    return mol


def apply_vib_mode_for_frequency(app: Any) -> None:
    """Perturb the active structure along the selected vib mode → Frequency calc."""
    from quantui.freq_calc import (
        DEFAULT_MODE_PERTURBATION_FRACTION,
        perturb_along_mode,
    )

    freq_result = getattr(app, "_last_vib_freq_result", None)
    molecule = getattr(app, "_last_vib_molecule", None)
    mode_dd = getattr(app, "vib_mode_dd", None)
    if freq_result is None or molecule is None or mode_dd is None:
        app.run_status.value = (
            "Open a Frequency result with normal modes in the Vibrational panel first."
        )
        return
    mode_number = mode_dd.value
    if not mode_number:
        app.run_status.value = "Select a vibrational mode first."
        return
    disps = getattr(freq_result, "displacements", None)
    if not disps:
        app.run_status.value = "This result has no saved normal-mode displacements."
        return

    fraction = float(
        getattr(
            app._freq_perturb_fraction,
            "value",
            DEFAULT_MODE_PERTURBATION_FRACTION,
        )
    )
    try:
        perturbed = perturb_along_mode(
            molecule,
            disps,
            int(mode_number) - 1,
            fraction=fraction,
        )
    except ValueError as exc:
        app.run_status.value = f"Could not apply mode displacement: {exc}"
        return

    freqs = getattr(freq_result, "frequencies_cm1", []) or []
    idx = int(mode_number) - 1
    freq_val = freqs[idx] if 0 <= idx < len(freqs) else None
    imag = "imaginary " if freq_val is not None and freq_val < 0 else ""
    freq_note = f" ({imag}{freq_val:.1f} cm⁻¹)" if freq_val is not None else ""
    app._set_molecule(
        perturbed,
        f"Mode {mode_number} perturbation ({fraction:.0%} scale){freq_note}",
    )
    app.calc_type_dd.value = "Frequency"
    app._seed_dd.value = ""
    # The displaced geometry is deliberately off the stationary point: it must
    # be re-optimized before its frequencies mean anything, whatever the box
    # was last left at for Frequency.
    app._freq_preopt_cb.disabled = False
    app._freq_preopt_cb.value = True
    _update_freq_perturb_seed_ui(app, "")
    app.run_status.value = (
        f"Applied mode {mode_number} displacement — ready to rerun Frequency."
    )


def _refresh_seed_options(
    app: Any, dropdown: Any, *, include_freq_seeds: bool = False
) -> None:
    """Populate a seed dropdown filtered by strict atom+coord match.

    Shared helper used by Geometry Opt, Frequency, UV-Vis (TD-DFT), and NMR.
    Lists geometry-opt final frames and Frequency results (mode perturbation).
    Filter cascade:

    1. No active molecule → list every geo-opt result (no filter; lets the
       user browse history before loading anything).
    2. Formula mismatch → exclude (cheap pre-filter; avoids disk reads).
    3. Same formula, but the candidate's ``trajectory.json`` starting frame
       has a different atom list (in order) OR an RMSD greater than
       ``_SEED_GEOMETRY_RMSD_TOLERANCE`` against the active molecule's
       coordinates → exclude.
    4. Atoms match AND RMSD within tolerance → include.

    If the active molecule's coordinates can't be read (e.g. fresh app with
    no molecule built yet) or a candidate's trajectory.json is malformed,
    falls back to the formula-only filter for that candidate.
    """
    from quantui.results_storage import list_results, load_result

    current_formula: str | None = None
    current_atoms = None
    current_coords = None
    mol = getattr(app, "_molecule", None)
    if mol is not None:
        try:
            current_formula = mol.get_formula()
        except Exception:
            current_formula = None
        try:
            import numpy as _np

            current_atoms = list(mol.atoms)
            current_coords = _np.array(mol.coordinates, dtype=float)
        except Exception:
            current_atoms = None
            current_coords = None

    options = [("(use current molecule)", "")]
    for d in list_results():
        try:
            data = load_result(d)
            if data.get("calc_type") != "geometry_opt":
                continue
            if current_formula is not None and data.get("formula") != current_formula:
                continue
            traj_file = d / "trajectory.json"
            if not traj_file.exists():
                continue
            # Strict atom + coord match when we have something to compare to.
            if current_atoms is not None and current_coords is not None:
                # Seeds load the *final* optimized frame; match against that
                # geometry rather than the pre-optimization starting structure.
                final_geom = _load_final_geometry(d)
                if final_geom is not None:
                    cand_atoms, cand_coords = final_geom
                    if not _geometries_match(
                        current_atoms, current_coords, cand_atoms, cand_coords
                    ):
                        continue
                # If starting geometry can't be read, fall through to
                # formula-only match (don't punish the user for a malformed
                # trajectory.json on an otherwise-matching result).
            ts = data.get("timestamp", d.name[:19])
            # Every entry here is a geometry_opt result; prefix the label so the
            # user can see the seed is an optimized geometry, not a raw input.
            label = (
                f"⚙ Geom-opt · {data['formula']}  "
                f"{data['method']}/{data['basis']}  —  {ts}"
            )
            options.append((label, str(d)))
        except Exception:
            continue

    from quantui.freq_calc import FREQ_SEED_PREFIX

    if include_freq_seeds:
        for d in list_results():
            try:
                data = load_result(d)
                if data.get("calc_type") != "frequency":
                    continue
                ir = (data.get("spectra") or {}).get("ir") or {}
                if not ir.get("displacements"):
                    continue
                if (
                    current_formula is not None
                    and data.get("formula") != current_formula
                ):
                    continue
                if current_atoms is not None and current_coords is not None:
                    freq_geom = _load_freq_result_geometry(d)
                    if freq_geom is not None:
                        cand_atoms, cand_coords = freq_geom
                        if not _geometries_match(
                            current_atoms, current_coords, cand_atoms, cand_coords
                        ):
                            continue
                ts = data.get("timestamp", d.name[:19])
                n_imag = sum(1 for f in ir.get("frequencies_cm1") or [] if f < 0)
                imag_note = f", {n_imag} imag" if n_imag else ""
                label = (
                    f"Freq · {data['formula']}  "
                    f"{data['method']}/{data['basis']}{imag_note}  —  {ts}"
                )
                options.append((label, f"{FREQ_SEED_PREFIX}{d}"))
            except Exception:
                continue
    dropdown.options = options


def refresh_seed_options(app: Any) -> None:
    """Populate the (shared) seed-geometry dropdown with saved optimisations.

    Used by Geometry Opt, Frequency, UV-Vis (TD-DFT), and NMR Shielding —
    only one of which is ever visible at a time, so there is exactly one
    dropdown to refresh. Superseded the three near-identical
    ``refresh_{geo,freq,tddft}_seed_options`` wrappers that used to exist here.
    """
    include_freq = getattr(app, "calc_type_dd", None)
    if include_freq is not None and include_freq.value == "IRC":
        _refresh_ts_seed_options(app, app._seed_dd)
        return
    include_freq_seeds = include_freq is not None and include_freq.value == "Frequency"
    _refresh_seed_options(app, app._seed_dd, include_freq_seeds=include_freq_seeds)


def _refresh_ts_seed_options(app: Any, dropdown: Any) -> None:
    """IRC: list Transition State results (same formula as the molecule).

    Unlike the optimization seeds, the geometry is not matched against the
    current molecule: the transition state an IRC starts from is, by
    construction, not the guess the user built.
    """
    from quantui.results_storage import list_results, load_result

    mol = getattr(app, "_molecule", None)
    formula = None
    if mol is not None:
        try:
            formula = mol.get_formula()
        except Exception:
            formula = None
    options = [("(use current molecule)", "")]
    for d in list_results():
        try:
            data = load_result(d)
            if data.get("calc_type") != "transition_state":
                continue
            if formula is not None and data.get("formula") != formula:
                continue
            if not (d / "trajectory.json").exists():
                continue
            ts_block = (data.get("spectra") or {}).get("transition_state") or {}
            n_imag = ts_block.get("n_imaginary")
            mark = "1 imag" if n_imag == 1 else f"{n_imag} imag — not a TS"
            options.append(
                (
                    f"⛰ TS · {data['formula']}  {data['method']}/{data['basis']}, "
                    f"{mark}  —  {data.get('timestamp', d.name[:19])}",
                    str(d),
                )
            )
        except Exception:
            continue
    dropdown.options = options


def refresh_ts_product_options(app: Any) -> None:
    """Transition State: list possible product structures.

    Saved Geometry Opt results (final geometry) with the same atoms in the
    same order as the current molecule, excluding results at the current
    geometry (that is the reactant). Keeps the selection when it is still
    listed.
    """
    from quantui.results_storage import list_results, load_result

    dd = app._ts_product_dd
    previous = dd.value
    mol = getattr(app, "_molecule", None)
    cur_atoms = cur_coords = None
    formula = None
    if mol is not None:
        try:
            import numpy as _np

            formula = mol.get_formula()
            cur_atoms = list(mol.atoms)
            cur_coords = _np.asarray(mol.coordinates, dtype=float)
        except Exception:
            cur_atoms = cur_coords = formula = None
    options = [
        ("(none — search from the current geometry)", ""),
        ("Paste product XYZ…", TS_PRODUCT_XYZ),
    ]
    for d in list_results():
        try:
            data = load_result(d)
            if data.get("calc_type") != "geometry_opt":
                continue
            if formula is not None and data.get("formula") != formula:
                continue
            final = _load_final_geometry(d)
            if final is None:
                continue
            atoms, coords = final
            if cur_atoms is not None:
                if list(atoms) != cur_atoms:
                    continue  # different atom order: cannot be interpolated
                if _geometries_match(cur_atoms, cur_coords, atoms, coords):
                    continue  # the current molecule itself
            options.append(
                (
                    f"⚙ Geom-opt · {data['formula']}  "
                    f"{data['method']}/{data['basis']}  —  "
                    f"{data.get('timestamp', d.name[:19])}",
                    str(d),
                )
            )
        except Exception:
            continue
    dd.options = options
    values = [v for _label, v in options]
    dd.value = previous if previous in values else ""
    update_ts_product_ui(app)


def update_ts_product_ui(app: Any, change: Any = None) -> None:
    """Show the XYZ box / image count / note for the selected product."""
    value = app._ts_product_dd.value or ""
    app._ts_product_xyz.layout.display = "" if value == TS_PRODUCT_XYZ else "none"
    app._ts_n_images_si.layout.display = "" if value else "none"
    if value:
        app._ts_product_note.value = (
            f'<span style="font-size:12px;color:{_theme.css.TEXT_SECONDARY}">'
            "The current molecule is the <b>reactant</b>. The run first builds "
            "a path of images between reactant and product (IDPP "
            "interpolation), computes each image's energy, then searches for "
            "the transition state from the <b>highest-energy image</b>. Both "
            "structures must list the same atoms in the same order.</span>"
        )
    else:
        app._ts_product_note.value = ""


def resolve_ts_product(app: Any, reactant: Any, *, log: Any | None = None) -> Any:
    """The product :class:`~quantui.molecule.Molecule` for this run, or None.

    A pasted XYZ takes the reactant's charge and multiplicity; a saved
    result keeps its own (the guess builder checks they match).
    """
    value = getattr(getattr(app, "_ts_product_dd", None), "value", "") or ""
    if not value:
        return None
    from quantui.molecule import Molecule

    if value == TS_PRODUCT_XYZ:
        from quantui.molecule import parse_xyz_input

        text = app._ts_product_xyz.value or ""
        if not text.strip():
            raise ValueError(
                "Product is set to 'Paste product XYZ' but the box is empty. "
                "Paste the product's coordinates, or set Product to (none)."
            )
        atoms, coords = parse_xyz_input(text)
        product = Molecule(
            atoms,
            coords,
            charge=reactant.charge,
            multiplicity=reactant.multiplicity,
            validate_spin=False,
        )
        source = "pasted XYZ"
    else:
        from quantui.results_storage import load_trajectory

        frames, _ = load_trajectory(Path(value))
        if not frames:
            raise ValueError(f"No geometry saved in {Path(value).name}.")
        product = frames[-1]
        source = Path(value).name
    if log is not None:
        log.write(
            f"\nProduct structure ({source}): {product.get_formula()}, "
            f"{len(product.atoms)} atoms. Reactant: the current molecule.\n"
        )
    return product


def _gate_preopt_for_seed(app: Any, path_str: str) -> None:
    """Frequency / UV-Vis: set the pre-opt checkbox from the selected seed.

    - An optimized seed (a Geometry Opt result) is already at a minimum, so
      re-optimizing first is redundant: untick and disable.
    - A mode-displaced Frequency seed is deliberately *off* the minimum (the
      point is to step away from a saddle point), and frequencies there mean
      nothing until it is re-optimized: tick it and leave it enabled
      (this path used to disable it).
    - No seed: enable.
    """
    from quantui.freq_calc import is_freq_mode_seed

    if path_str and is_freq_mode_seed(path_str):
        app._freq_preopt_cb.disabled = False
        app._freq_preopt_cb.value = True
    elif path_str:
        app._freq_preopt_cb.value = False
        app._freq_preopt_cb.disabled = True
    else:
        app._freq_preopt_cb.disabled = False


def on_seed_changed(app: Any, change: Any) -> None:
    """Update the seed note; gate the pre-opt checkbox where a seed makes it
    redundant.

    Superseded the three near-identical ``on_{geo,freq,tddft}_seed_changed``
    handlers — the dropdown is now one shared widget, so one
    handler suffices, made calc-type-aware where the three used to differ:

    - **Frequency / UV-Vis (TD-DFT):** see :func:`_gate_preopt_for_seed` —
      an optimised seed disables ``_freq_preopt_cb``; a mode-displaced
      Frequency seed ticks it, since that geometry must be re-optimised.
    - **Geometry Opt (and everything else):** leave that checkbox alone. For
      Geometry Opt specifically, "optimise before the calculation" is
      meaningless — the optimisation *is* the calculation — and for other
      calc types the checkbox isn't seed-related at all.

    See ``on_calc_type_changed`` for the mirror image of this: it re-evaluates
    ``_freq_preopt_cb.disabled`` on every switch into/out of Frequency/UV-Vis,
    since the shared dropdown can carry a stale value in from the other one.
    """
    ct = app.calc_type_dd.value
    path_str = change["new"]
    if ct in ("Frequency", "UV-Vis (TD-DFT)"):
        _gate_preopt_for_seed(app, path_str)
    if ct == "Frequency":
        _update_freq_perturb_seed_ui(app, path_str)
    if path_str:
        from quantui.freq_calc import is_freq_mode_seed

        if is_freq_mode_seed(path_str):
            app._seed_note.value = (
                f'<span style="font-size:12px;color:{_theme.css.ACCENT_SUCCESS}">'
                "✓ The run will start from the selected Frequency geometry "
                "displaced along the chosen normal mode. The displaced "
                "geometry is not a minimum, so it is re-optimized first "
                "(geometry optimization before the calculation is on)."
                "</span>"
            )
        else:
            app._seed_note.value = (
                f'<span style="font-size:12px;color:{_theme.css.ACCENT_SUCCESS}">'
                "✓ The run will start from the selected result's final geometry "
                "instead of the current molecule."
                "</span>"
            )
    else:
        app._seed_note.value = ""


def on_solvent_cb_changed(app: Any, change: Any) -> None:
    """Show or hide solvent dropdown based on checkbox state."""
    app.solvent_dd.layout.display = "" if change["new"] else "none"


def on_clear_log(app: Any, btn: Any) -> None:
    """Clear the live run output panel — but never mid-run.

    The button is disabled while a calc runs (``_do_run``), but guard here too:
    clearing mid-run wipes the header + in-progress output while the background
    thread keeps appending, leaving a confusing headerless log. Use Cancel to
    stop a run, then Clear.
    """
    if getattr(app, "_calc_running", False):
        app.run_status.value = "Can't clear while a calculation is running."
        return
    app.run_output.clear_output()


def _preopt_small(text: str, color: str = _theme.css.TEXT_SECONDARY) -> str:
    return f'<small style="color:{color}">{text}</small>'


# RMS atomic displacement (Å) below which a pre-optimization is treated as
# having changed nothing, so the animation pane and the Keep/Revert buttons are
# suppressed entirely.
#
# Rationale for the value: typical bond lengths are ~1.0-1.5 Å, so a 0.05 Å RMS
# displacement is a few percent — invisible at viewer scale, and animating it
# shows a molecule that appears to sit still. Deliberately conservative: it is
# far better to show a real-but-small change than to hide one, so this is set
# well below the ~0.1 Å where motion actually becomes perceptible.
#
# Note this is a much coarser test than the 1e-3 Å the status text used to use
# to pick its wording — that threshold only distinguished "mathematically zero"
# from "nonzero", which is not the question a user is asking.
_PREOPT_NEGLIGIBLE_RMSD_A = 0.05


def on_preopt_preview(app: Any, btn: Any = None) -> None:
    """Run the classical pre-opt on demand and animate the relaxation in-place.

    Instead of the pre-opt being a silent step inside the run, the user
    previews it here — watches the bonded-FF relaxation animate in the
    Calculate tab — then Keeps or Reverts it. The pre-opt runs on a
    background thread; UI updates are marshalled back to the main thread.
    """
    mol = getattr(app, "_molecule", None)
    if mol is None:
        app.preopt_preview_box.layout.display = ""
        app.preopt_preview_status.value = _preopt_small("Load a molecule first.")
        return
    app.preopt_preview_btn.disabled = True
    app.preopt_accept_btn.disabled = True
    app.preopt_reset_btn.disabled = True
    app.preopt_preview_box.layout.display = ""
    app.preopt_preview_status.value = _preopt_small(
        "Pre-optimizing — watch it relax below…"
    )
    try:
        app._activity_begin("Previewing pre-optimization…", kind="ui")
    except Exception:
        pass
    threading.Thread(
        target=_preopt_preview_worker, args=(app, mol), daemon=True
    ).start()


def _preopt_preview_worker(app: Any, mol: Any) -> None:
    """Background: run the trajectory-capturing pre-opt, then update UI on main."""
    from quantui.preopt import preoptimize_with_trajectory

    try:
        relaxed, rmsd, frames = preoptimize_with_trajectory(mol)
    except Exception as exc:  # noqa: BLE001 — surface as an inline message
        app._queue_main_thread_callback(_preopt_preview_failed, app, str(exc))
        return
    app._queue_main_thread_callback(_preopt_preview_done, app, relaxed, rmsd, frames)


def _preopt_preview_done(app: Any, relaxed: Any, rmsd: float, frames: Any) -> None:
    """Main thread: animate the relaxation + reveal Keep/Revert.

    When the relaxation barely moved the geometry, the animation and the
    Keep/Revert pair are **suppressed** — see ``_PREOPT_NEGLIGIBLE_RMSD_A``.
    """
    from quantui.app_visualization import build_preopt_preview_html

    app.preopt_preview_box.layout.display = ""  # ensure visible when results land
    app.preopt_preview_btn.disabled = False

    if rmsd <= _PREOPT_NEGLIGIBLE_RMSD_A:
        # Nothing to show or decide — but a 0 Å result has two very different
        # causes, and conflating them misleads. Either the
        # bonded FF ran and the geometry was already fine (an honest no-op), or
        # the FF could not build a model at all — a metal complex, where
        # DetermineBonds raises and preoptimize() returns the input unchanged.
        # Calling the latter "your geometry is already reasonable" tells a
        # student their scattered metal structure is good. Probe which case this
        # is and word it truthfully.
        from quantui.preopt import preopt_engine_label, preopt_support

        unsupported = preopt_support(relaxed)
        engine = preopt_engine_label(relaxed) or "MMFF94/UFF"
        app._preopt_relaxed_mol = None
        app.preopt_preview_output.clear_output()
        app.preopt_preview_output.layout.display = "none"
        app._preopt_actions_box.layout.display = "none"
        app.preopt_accept_btn.disabled = True
        app.preopt_reset_btn.disabled = True
        if unsupported is not None:
            app.preopt_preview_status.value = _preopt_small(
                "Classical pre-optimization isn't available for this structure. "
                f"{unsupported}. Make sure the starting geometry is sensible first "
                "(a bundled inorganic example or an XYZ paste are good starting "
                "points).",
                _theme.css.ACCENT_WARNING,
            )
        else:
            app.preopt_preview_status.value = _preopt_small(
                f"Pre-optimization ({engine}) found <b>no meaningful change</b> — "
                f"RMSD {rmsd:.3f} Å. Your geometry is already reasonable, so there "
                "is nothing to keep or revert; the calculation will use it as-is.",
                _theme.css.TEXT_LABEL,
            )
        try:
            app._activity_end(kind="ui")
        except Exception:
            pass
        return

    # Meaningful change: restore the panes (a previous preview may have hidden
    # them) and show the comparison.
    app._preopt_relaxed_mol = relaxed
    app.preopt_preview_output.layout.display = ""
    app._preopt_actions_box.layout.display = ""
    try:
        bg = app._plotly_theme_colors()["scene_bgcolor"]
    except Exception:
        bg = "white"
    try:
        preview = build_preopt_preview_html(list(relaxed.atoms), frames, bgcolor=bg)
        app._set_html_output(app.preopt_preview_output, preview)
    except Exception as exc:  # noqa: BLE001
        app.preopt_preview_output.clear_output()
        with app.preopt_preview_output:
            display(
                HTML(
                    _preopt_small(
                        f"Preview render failed: {html.escape(str(exc))}",
                        _theme.css.ACCENT_ERROR,
                    )
                )
            )

    from quantui.preopt import preopt_engine_label

    engine = preopt_engine_label(relaxed) or "MMFF94/UFF"
    app.preopt_preview_status.value = _preopt_small(
        f"Relaxed ({engine}): moved <b>{rmsd:.3f} Å</b> (RMSD) from your "
        "input. Use ⇄ or the slider below to compare input vs relaxed, then "
        "Keep it or revert.",
        _theme.css.TEXT_LABEL,
    )
    app.preopt_accept_btn.disabled = False
    app.preopt_reset_btn.disabled = False
    try:
        app._activity_end(kind="ui")
    except Exception:
        pass


def _preopt_preview_failed(app: Any, msg: str) -> None:
    app.preopt_preview_status.value = _preopt_small(
        f"Preview failed: {msg}", _theme.css.ACCENT_ERROR
    )
    app.preopt_preview_btn.disabled = False
    try:
        app._activity_end(kind="ui")
    except Exception:
        pass


def on_preopt_accept(app: Any, btn: Any = None) -> None:
    """Make the previewed relaxed geometry the active molecule."""
    relaxed = getattr(app, "_preopt_relaxed_mol", None)
    if relaxed is None:
        return
    app._set_molecule(relaxed, "Pre-optimized (MMFF94/UFF — accepted from preview)")
    # The active geometry IS the relaxed one now; the run uses it as-is (there is
    # no silent pre-opt step to disable — classical pre-opt is Preview-only).
    app._preopt_relaxed_mol = None
    app.preopt_preview_box.layout.display = "none"
    app.preopt_preview_output.clear_output()
    app.preopt_preview_status.value = ""
    app.run_status.value = "Pre-optimized geometry accepted."


def on_preopt_reset(app: Any, btn: Any = None) -> None:
    """Discard the preview; the original active geometry is untouched."""
    app._preopt_relaxed_mol = None
    app.preopt_preview_box.layout.display = "none"
    app.preopt_preview_output.clear_output()
    app.preopt_preview_status.value = ""
    # Drop any stale "Pre-optimized geometry accepted." left from a prior accept.
    if not app._calc_running:
        app.run_status.value = ""


def on_accumulate(app: Any, btn: Any) -> None:
    """Add the latest result to the in-session comparison list."""
    r = app._last_result
    if r is None:
        return
    app._results.append(r)
    app._refresh_comparison()


def on_clear(app: Any, btn: Any) -> None:
    """Clear in-session comparison results and rendered output."""
    app._results.clear()
    app.comparison_output.clear_output()


def on_compare_refresh(app: Any, btn: Any) -> None:
    """Refresh Compare selector options from saved results."""
    app._populate_compare_list()


def _compare_warning_html(warnings: list) -> str:
    """Amber box naming why the compared energies are not like with like."""
    if not warnings:
        return ""
    items = "".join(f'<li style="margin:2px 0">{html.escape(w)}</li>' for w in warnings)
    return (
        f'<div style="border:1px solid {_theme.css.ACCENT_WARNING};'
        f"background:{_theme.css.SURFACE_WARNING_BG};border-radius:6px;"
        f'padding:8px 12px;margin:8px 0;font-size:13px;color:{_theme.css.TEXT_BODY}">'
        f'<b style="color:{_theme.css.ACCENT_WARNING}">&#9888; These results are '
        "not directly comparable</b>"
        f'<ul style="margin:4px 0 0;padding-left:18px">{items}</ul></div>'
    )


def on_compare(app: Any, btn: Any, *, layout_fn: Any) -> None:
    """Render selected saved results in the Compare tab.

    Any selection is allowed, with an amber warning when the molecules or
    levels of theory differ; energies are shown as ΔE in kJ/mol relative to
    the first ticked result, with short labels instead of folder IDs, and the
    chart follows the theme (UX-18; DEC-035 item 4).
    """
    from pathlib import Path

    selected = app.compare_select.value
    if not selected or selected == ("",):
        return
    app.compare_output.clear_output(wait=True)
    from quantui import summary_from_saved_result
    from quantui.comparison import (
        comparison_mismatches,
        comparison_table_html,
        unique_short_labels,
    )
    from quantui.results_storage import load_result

    summaries = []
    valid_dirs: list[Any] = []
    datas: list[dict] = []
    crystal_dirs: list[Any] = []
    for path_str in selected:
        if not path_str:
            continue
        try:
            data = load_result(Path(path_str))
            if str(data.get("schema") or "").startswith("quantui.periodic/"):
                # Crystal runs get their own table and DOS overlay (QE.7b).
                crystal_dirs.append(Path(path_str))
                continue
            summaries.append(summary_from_saved_result(data))
            valid_dirs.append(Path(path_str))
            datas.append(data)
        except Exception as exc:
            with app.compare_output:
                display(
                    HTML(
                        f'<p style="color:{_theme.css.ACCENT_ERROR}">'
                        "Error loading result: "
                        f"{html.escape(str(exc))}</p>"
                    )
                )
    if crystal_dirs:
        app._compare_last_selection = tuple(selected)
        with app.compare_output:
            display(
                HTML(_crystal_comparison_html(app, crystal_dirs, mixed=bool(summaries)))
            )
            _crystal_analyse_buttons(app, crystal_dirs, layout_fn=layout_fn)
    if not summaries:
        return
    # Repeats of the same calculation get their date (and a counter) added.
    for s_, lbl in zip(summaries, unique_short_labels(summaries)):
        s_.label = lbl
    app._compare_last_selection = tuple(selected)
    # λ comparison: screening candidates by reorganization energy is
    # the workflow this calculation type exists for, and a single λ is hard to
    # judge without others beside it.
    _reorg_entries = [
        (d.get("formula", p.name), d)
        for p, d in zip(valid_dirs, datas)
        if d.get("calc_type") == "reorganization_energy"
    ]

    with app.compare_output:
        if len(summaries) > 1:
            display(HTML(_compare_warning_html(comparison_mismatches(summaries))))
        display(HTML(comparison_table_html(summaries, reference_index=0)))
        if _reorg_entries:
            from quantui.app_formatters import reorg_comparison_html

            display(HTML(reorg_comparison_html(_reorg_entries)))
        if len(summaries) > 1:
            _chart = _comparison_chart_html(summaries, app=app)
            if _chart:
                display(HTML(_chart))
        if valid_dirs:
            btns = []
            for s, rdir in zip(summaries, valid_dirs):
                short = s.label
                button = widgets.Button(
                    description=f"→ Analyse  {short}"[:48],
                    button_style="info",
                    layout=layout_fn(width="auto", max_width="340px"),
                    tooltip=f"Load {short} into the Analysis tab",
                )
                button.on_click(
                    lambda _, rd=rdir, b=button: app._history_load_analysis(
                        rd, source_btns=(b,)
                    )
                )
                btns.append(button)
            display(
                widgets.HTML(
                    f'<p style="margin:12px 0 4px;color:{_theme.css.TEXT_SLATE_DARK};'
                    'font-size:13px;font-weight:600">Analyse a result:</p>'
                )
            )
            display(widgets.VBox(btns, layout=layout_fn(gap="4px")))


def _crystal_comparison_html(app: Any, dirs: list, *, mixed: bool = False) -> str:
    """Comparison table + DOS overlay for the ticked crystal runs (QE.7b)."""
    from quantui.periodic.history import (
        comparison_table_html,
        load_periodic,
        plot_dos_overlay,
    )

    results, errors = [], []
    for d in dirs:
        try:
            results.append(load_periodic(Path(d)))
        except Exception as exc:  # noqa: BLE001 — shown below
            errors.append(f"{Path(d).name}: {exc}")
    parts = [
        f'<h4 style="margin:10px 0 4px">Crystal runs ({len(results)})</h4>',
    ]
    if mixed:
        parts.append(
            f'<p style="color:{_theme.css.TEXT_SECONDARY};font-size:13px">'
            "Crystal and molecular results are compared separately: a "
            "periodic energy per cell is not on the same scale as a "
            "molecule's.</p>"
        )
    if results:
        labels = []
        seen: Dict[str, int] = {}
        for r in results:
            base = r.label or r.formula
            seen[base] = seen.get(base, 0) + 1
            labels.append(base if seen[base] == 1 else f"{base} ({seen[base]})")
        parts.append(comparison_table_html(results, labels))
        if any(r.dos is not None for r in results):
            try:
                from quantui.app_compare_tools import series_colors
                from quantui.plotly_embed import figure_html

                palette_id = str(
                    getattr(getattr(app, "theme_btn", None), "value", "") or "Dark"
                )
                fig = plot_dos_overlay(
                    results, labels, colors=series_colors(palette_id)
                )
                parts.append(
                    '<div style="max-width:900px;margin:10px 0" '
                    'aria-label="DOS overlay">'
                    + figure_html(fig, config={"displaylogo": False})
                    + "</div>"
                )
            except Exception as exc:  # noqa: BLE001 — the table is shown
                logger.warning("crystal DOS overlay failed: %s", exc)
        else:
            parts.append(
                f'<p style="color:{_theme.css.TEXT_SECONDARY};font-size:13px">'
                "None of these runs computed a DOS; run “Density of states” "
                "or “Band structure + DOS” to overlay them.</p>"
            )
    for err in errors:
        parts.append(
            f'<p style="color:{_theme.css.ACCENT_ERROR}">Error loading result: '
            f"{html.escape(err)}</p>"
        )
    return "".join(parts)


def _crystal_analyse_buttons(app: Any, dirs: list, *, layout_fn: Any) -> None:
    btns = []
    for d in dirs:
        name = Path(d).name
        button = widgets.Button(
            description=f"→ Analyse  {name[27:] or name}"[:48],
            button_style="info",
            layout=layout_fn(width="auto", max_width="340px"),
            tooltip=f"Load {name} into the Analysis tab",
        )
        button.on_click(
            lambda _, rd=Path(d), b=button: app._history_load_analysis(
                rd, source_btns=(b,)
            )
        )
        btns.append(button)
    display(widgets.VBox(btns, layout=layout_fn(gap="4px")))


def rerender_compare_for_theme(app: Any) -> None:
    """Redraw the last comparison so its chart takes the new theme colours."""
    last = getattr(app, "_compare_last_selection", None)
    if not last or not getattr(app.compare_output, "outputs", ()):
        return
    if tuple(app.compare_select.value) != tuple(last):
        return
    app._on_compare(None)


def sync_compare_controls(app: Any) -> None:
    """Empty state / "tick two" hint / Compare button, from the list (UX-17)."""
    sel = getattr(app, "compare_select", None)
    if sel is None:
        return
    has_results = any(val not in ("", None) for _lbl, val in sel.options)
    loading = any("loading" in str(lbl) for lbl, _v in sel.options)
    n = len(sel.value)
    empty = getattr(app, "_compare_empty_html", None)
    if empty is not None:
        empty.layout.display = "none" if (has_results or loading) else ""
    sel.layout.display = "" if (has_results or loading) else "none"
    hint = getattr(app, "_compare_hint_html", None)
    if hint is not None:
        hint.layout.display = "" if has_results and n < 2 else "none"
    app.compare_btn.layout.display = "" if n >= 2 else "none"
    app.compare_clear_btn.layout.display = "" if n >= 1 else "none"


def on_compare_clear(app: Any, btn: Any) -> None:
    """Clear Compare tab selection and output area."""
    app.compare_select.value = ()
    app.compare_output.clear_output()
    app._compare_last_selection = None
    sync_compare_controls(app)


def on_past_refresh(app: Any, btn: Any) -> None:
    """Refresh History, first saving any batch jobs that finished since."""
    from quantui.app_slurm import ingest_finished_jobs_on_startup

    ingest_finished_jobs_on_startup(app)
    app._refresh_results_browser()


def on_copy_results_path(app: Any, btn: Any) -> None:
    """Copy results directory path to clipboard and show transient status."""
    p = app._get_results_dir()
    p.mkdir(parents=True, exist_ok=True)
    path_str = str(p).replace("\\", "\\\\").replace("'", "\\'")
    display(Javascript(f"navigator.clipboard.writeText('{path_str}')"))
    # The kernel cannot see whether the browser allowed the clipboard write
    # (it needs a secure context), so do not claim success outright.
    from quantui.utils import path_html

    app.results_path_lbl.value = (
        f'<span style="color:{_theme.css.ACCENT_SUCCESS};font-size:13px">'
        f"Copied to clipboard (if the browser allowed it): {path_html(p)}"
        "</span>"
    )

    def _reset() -> None:
        time.sleep(3)
        app.results_path_lbl.value = (
            f'<span style="font-size:13px;color:{_theme.css.TEXT_SLATE}">'
            f"{path_html(p)}</span>"
        )

    try:
        threading.Thread(target=_reset, daemon=True).start()
    except RuntimeError:
        # The browser viewer (Pyodide) has no threads, and sleeping inline
        # would freeze the page: the "Copied" label just stays.
        pass


def on_reset_click(app: Any, btn: Any) -> None:
    """Reveal the perf-log reset confirmation controls."""
    app._reset_confirm_box.layout.display = ""


def on_confirm_yes(app: Any, btn: Any, *, reset_perf_log_fn: Any) -> None:
    """Reset performance log after confirmation and refresh summary stats."""
    reset_perf_log_fn()
    app._reset_confirm_box.layout.display = "none"
    app._refresh_perf_stats()


def on_confirm_no(app: Any, btn: Any) -> None:
    """Cancel perf-log reset confirmation prompt."""
    app._reset_confirm_box.layout.display = "none"


def on_log_clear(app: Any, btn: Any) -> None:
    """Clear rendered event-log output widgets in the Log tab."""
    app._log_output_html.value = f'<span style="color:{_theme.css.TEXT_SUBTLE};font-size:13px">Log cleared.</span>'
    app._log_source_lbl.value = ""


def on_clear_log_cache(app: Any, _unused: Any = None) -> None:
    """First click handler for event-log cache clear workflow."""
    app._clear_log_cache_confirm_btn.layout.display = ""
    app._clear_log_cache_btn.disabled = True


def on_clear_log_cache_confirm(app: Any, *, calc_log_mod: Any) -> None:
    """Second click handler that clears persisted event log and restores UI."""
    try:
        calc_log_mod.log_event(
            "log_cleared",
            "Session event log cleared by user",
            session_id=app._session_id,
        )
        calc_log_mod.clear_event_log()
    except Exception:
        pass
    app._clear_log_cache_confirm_btn.layout.display = "none"
    app._clear_log_cache_btn.disabled = False


def on_help_toggle(app: Any, _unused: Any = None) -> None:
    """Toggle visibility of the floating Help overlay panel."""
    visible = app.help_tab_panel.layout.display != "none"
    app.help_tab_panel.layout.display = "none" if visible else ""


def on_help_topic_changed(app: Any, change: Any = None) -> None:
    """Refresh help topic content after selector changes."""
    _ = change
    app._render_help_topic()


def on_issue_btn(app: Any, _unused: Any = None) -> None:
    """Toggle the issue-report overlay; opening resets the form."""
    if app._issue_overlay.layout.display != "none":
        app._issue_overlay.layout.display = "none"
        return
    app._issue_textarea.value = ""
    app._issue_status_html.value = ""
    app._issue_cancel_btn.description = "Cancel"
    # Who sees the report depends on the deployment (DEC-035 item 8).
    from quantui.app_builders import issue_intro_html

    app._issue_intro_html.value = issue_intro_html()
    app._issue_overlay.layout.display = ""


def on_issue_cancel(app: Any, _unused: Any = None) -> None:
    """Dismiss the issue-report overlay without saving."""
    app._issue_overlay.layout.display = "none"


def on_issue_submit(app: Any, *, issue_tracker_mod: Any) -> None:
    """Save the report (and send it to the instructor when configured).

    The dialog stays open with a confirmation that says where the report
    went; Cancel becomes Close.
    """
    text = app._issue_textarea.value.strip()
    if not text:
        app._issue_status_html.value = _theme.status_html(
            "error",
            "Please describe the issue before submitting.",
            font_size="12px",
        )
        return
    app._issue_submit_btn.disabled = True
    try:
        context = app._build_issue_context()
        if hasattr(issue_tracker_mod, "report_issue"):
            receipt = issue_tracker_mod.report_issue(
                description=text, context=context, session_id=app._session_id
            )
            issue_id, sent_to, send_error = (
                receipt.issue_id,
                receipt.sent_to,
                receipt.send_error,
            )
        else:  # a stand-in module with only log_issue (tests, older callers)
            issue_id = issue_tracker_mod.log_issue(
                description=text, context=context, session_id=app._session_id
            )
            sent_to = send_error = None
        if sent_to is not None:
            msg, color = (
                f"&#10003; Issue #{issue_id} sent to your instructor. Thank you!",
                _theme.css.ACCENT_SUCCESS,
            )
        elif send_error:
            msg, color = (
                f"&#9888; Issue #{issue_id} was saved on this computer, but it "
                "could not be sent to your instructor's folder "
                f"({html.escape(send_error)}). Please tell your instructor "
                "the issue number.",
                _theme.css.ACCENT_WARNING,
            )
        else:
            msg, color = (
                f"&#10003; Issue #{issue_id} saved on this computer. Thank you!",
                _theme.css.ACCENT_SUCCESS,
            )
        app._issue_status_html.value = (
            f'<span style="color:{color};font-size:12px">{msg}</span>'
        )
        app._issue_textarea.value = ""
        app._issue_cancel_btn.description = "Close"
    except Exception as exc:
        app._issue_status_html.value = _theme.status_html(
            "error", f"Save failed: {html.escape(str(exc))}", font_size="12px"
        )
    finally:
        app._issue_submit_btn.disabled = False


def on_expand_mol_input(app: Any, btn: Any, *, visualization_available: bool) -> None:
    """Expand molecule input section to show full editor and controls."""
    _ = btn
    app.mol_input_container.children = mol_input_children(
        app, expanded=True, visualization_available=visualization_available
    )


def on_method_help(app: Any, btn: Any) -> None:
    """Open help overlay focused on method guidance."""
    _ = btn
    app._show_help_topic("method")


def on_basis_help(app: Any, btn: Any) -> None:
    """Open help overlay focused on basis-set guidance."""
    _ = btn
    app._show_help_topic("basis_set")


def on_calc_type_help(app: Any, btn: Any) -> None:
    """Open help overlay focused on calculation-type guidance."""
    _ = btn
    if getattr(app, "calc_type_dd", None) is not None:
        if app.calc_type_dd.value == "PES Scan":
            app._show_help_topic("pes_scan")
            return
    app._show_help_topic("calc_type")


# Seconds the "Confirm shutdown" state stays armed before auto-reverting to
# "Exit". Long enough to read the warning and click again without being silently
# disarmed mid-decision, short enough that a stray arming click doesn't leave the
# button primed indefinitely.
_EXIT_CONFIRM_TIMEOUT_S = 15.0


def on_exit_clicked(app: Any, _unused: Any = None) -> None:
    """Two-stage exit: arm a confirmation on first click, shut down on second.

    Exit kills the parent server process (``os.getppid()``). On a laptop that is
    just Voilà, but on a cluster/NCShare interactive session that parent *is* the
    job — a single stray click tears down the whole allocation. So the first
    click only arms a confirmation; the actual shutdown runs on the second click.
    """
    if getattr(app, "_exit_armed", False):
        _perform_exit(app)
        return
    _arm_exit(app)


def _arm_exit(app: Any) -> None:
    """Reveal the warning + Cancel and re-label Exit to ``Confirm shutdown``."""
    app._exit_armed = True
    app._exit_btn.description = "Confirm shutdown"
    app._exit_btn.button_style = "danger"
    app._exit_btn.tooltip = "Click again to stop the server and end this session"
    app._exit_btn.layout.width = "150px"
    _warn = "This stops the server and ends your session."
    if getattr(app, "_calc_running", False) or getattr(app, "_cal_running", False):
        # Shutdown kills the kernel mid-run; say so before the second click.
        _warn = (
            "A calculation is still running — it will be stopped and its "
            "result lost. " + _warn
        )
    app._exit_warn_html.value = (
        f'<span style="color:{_theme.css.ACCENT_ERROR};font-size:12px;align-self:center;'
        f'margin-right:4px">{_warn}</span>'
    )
    app._exit_warn_html.layout.display = ""
    app._exit_cancel_btn.layout.display = ""

    # Auto-disarm after a timeout so a stray arming click doesn't leave Exit
    # primed to shut down on the next unrelated click. Guard with a token so a
    # later arm/cancel cycle's timer can't disarm a newer armed state.
    token = object()
    app._exit_arm_token = token

    def _auto_disarm() -> None:
        time.sleep(_EXIT_CONFIRM_TIMEOUT_S)
        if getattr(app, "_exit_arm_token", None) is token and getattr(
            app, "_exit_armed", False
        ):
            _disarm_exit(app)

    threading.Thread(target=_auto_disarm, daemon=True).start()


def _disarm_exit(app: Any) -> None:
    """Revert the Exit button to its idle state."""
    app._exit_armed = False
    app._exit_arm_token = None
    app._exit_btn.description = "Exit"
    app._exit_btn.button_style = ""
    app._exit_btn.tooltip = "Shut down the QuantUI server and end this session"
    app._exit_btn.layout.width = "80px"
    app._exit_warn_html.layout.display = "none"
    app._exit_warn_html.value = ""
    app._exit_cancel_btn.layout.display = "none"


def on_exit_cancel(app: Any, _unused: Any = None) -> None:
    """Cancel an armed exit — keep the session running."""
    _disarm_exit(app)


def _perform_exit(app: Any) -> None:
    """Update UI and request shutdown of Voilà/Jupyter parent and kernel."""
    import os
    import signal

    app._exit_armed = False
    app._exit_arm_token = None
    app._exit_warn_html.layout.display = "none"
    app._exit_cancel_btn.layout.display = "none"
    app._exit_btn.description = "Exiting…"
    app._exit_btn.disabled = True
    # The welcome logo now lives in its own ``widgets.Image`` next to the
    # text. At shutdown hide the logo so the centered "QuantUI has shut
    # down" message isn't off-center.
    if hasattr(app, "_welcome_logo"):
        try:
            app._welcome_logo.layout.display = "none"
        except Exception:  # noqa: BLE001 — best-effort UI tweak
            pass
    app._welcome_html.value = (
        '<div style="display:flex;align-items:center;justify-content:center;'
        'padding:32px;gap:16px;width:100%">'
        f'<div style="font-size:20px;color:{_theme.css.TEXT_SLATE_DARK}">'
        "QuantUI has shut down. You may close this tab.</div>"
        "</div>"
    )

    def _do_exit() -> None:
        time.sleep(0.6)
        try:
            # Signal the Voilà/Jupyter server process (our parent) to exit cleanly.
            os.kill(os.getppid(), signal.SIGTERM)
        except Exception:
            pass
        # Terminate the kernel process regardless.
        os._exit(0)

    threading.Thread(target=_do_exit, daemon=True).start()


def on_cal_run(
    app: Any,
    btn: Any,
    *,
    benchmark_suite: Any,
    benchmark_suite_long: Any,
) -> None:
    """Start async calibration run and initialize calibration UI state."""
    _ = btn
    if getattr(app, "_cal_running", False):
        return
    # Not while a calculation runs: the calibration would time steps on a
    # busy machine and record those timings as the estimator's baseline
    # (audit APP-13).
    if getattr(app, "_calc_running", False) or getattr(
        app, "_slurm_active_request_id", None
    ):
        app._cal_step_label.layout.display = ""
        app._cal_step_label.value = (
            f'<span style="font-size:12px;color:{_theme.css.ACCENT_WARNING}">'
            "A calculation is running — calibrate once it has finished.</span>"
            '<br><span style="font-size:12px;color:transparent">.</span>'
        )
        return
    mode = app._cal_mode_toggle.value
    # The old ``"short" else "long"`` two-tier dispatch silently routed
    # tier 3 / tier 4 (and tier 1!) to the tier-2 suite,
    # which set ``progress_bar.max = 20`` while tier 1 only ran 8 steps
    # — the bar froze at 40% on completion. Use the 4-tier lookup so
    # ``max`` matches the actual step count.
    from quantui.benchmarks import _MODE_TO_SUITE

    suite = _MODE_TO_SUITE.get(mode, benchmark_suite)
    app._cal_stop_event = threading.Event()
    # Skip-current-step event, separate from the whole-run stop event.
    # Replaces the hard per-step timeout.
    app._cal_skip_event = threading.Event()
    app._cal_run_btn.disabled = True
    app._cal_mode_toggle.disabled = True
    app._cal_stop_btn.layout.display = ""
    app._cal_skip_btn.layout.display = ""
    app._cal_progress.max = len(suite)
    app._cal_progress.value = 0
    app._cal_progress.layout.display = ""
    app._cal_step_label.layout.display = ""
    app._cal_step_label.value = (
        f'<span style="font-size:12px;color:{_theme.css.TEXT_SLATE_DARK}">Starting…</span>'
        # Reserve a second invisible line so the live-message ticker
        # doesn't jump the accordion height.
        '<br><span style="font-size:12px;color:transparent">.</span>'
    )
    app._cal_results_html.value = ""
    app._cal_running = True
    app.run_btn.disabled = True

    threading.Thread(target=app._do_calibration, daemon=True).start()


def on_cal_stop(app: Any, btn: Any) -> None:
    """Signal any active calibration run to stop at the next safe point."""
    _ = btn
    if hasattr(app, "_cal_stop_event"):
        app._cal_stop_event.set()


def on_cal_skip(app: Any, btn: Any) -> None:
    """Signal the active calibration to skip the CURRENT step + continue.

    Replaces the per-step timeout (added after a near-finishing benzene
    B3LYP/6-31G* freq calc got cut off at the 1800 s tier-4 cap). The
    worker is killed, the step is marked
    ``skipped``, the event is cleared inside ``run_calibration``, and
    the loop moves on to the next step.
    """
    _ = btn
    if hasattr(app, "_cal_skip_event"):
        app._cal_skip_event.set()


def _cal_status_text(status: str) -> str:
    """Render a benchmark-step status code as a glanceable HTML cell."""
    return {
        "ok": "✓",
        "timed_out": "⏱ timed out",
        "stopped": "■ stopped",
        "skipped": "⏭ skipped",
        "error": "✗ error",
        "running": "▶ running",
    }.get(status, status)


def _cal_table_html(steps_so_far, total: int, *, in_flight_step=None) -> str:
    """Render the calibration results table.

    Called incrementally — after every completed step — so the user sees
    rows accumulate in real time instead of waiting for the whole tier
    to finish. ``steps_so_far`` is the list of
    ``BenchmarkStep`` objects completed; ``in_flight_step`` (optional)
    is a dict ``{label, n_electrons, n_basis, status, elapsed_s}`` that
    appends a "running" row at the bottom while a step is mid-execution.

    For failed steps (error / timeout / skipped) we render an inline
    italic line below the status cell with a truncated ``error_msg``,
    so the user can see WHY a step failed without having to open
    ``calibration.json`` (added after MP2/CCSD on H₂O/cc-pVDZ silently
    'errored' with no on-screen explanation).
    """
    import html as _html_mod

    row_tpl = (
        "<tr>"
        '<td style="padding:2px 12px 2px 0;font-size:12px">{label}</td>'
        '<td style="padding:2px 8px 2px 0;font-size:12px;text-align:right">{ne}</td>'
        '<td style="padding:2px 8px 2px 0;font-size:12px;text-align:right">{nb}</td>'
        '<td style="padding:2px 8px 2px 0;font-size:12px;text-align:right">{t:.2f} s</td>'
        '<td style="padding:2px 0;font-size:12px">{status}{detail}</td>'
        "</tr>"
    )

    def _err_detail(s) -> str:
        # Show err_msg inline only for non-ok terminal statuses.
        msg = getattr(s, "error_msg", "") or ""
        if not msg or s.status in ("ok", "running"):
            return ""
        # Truncate hard so a verbose PySCF traceback can't blow up the row.
        if len(msg) > 140:
            msg = msg[:137] + "…"
        return (
            f'<br><span style="color:{_theme.css.TEXT_SUBTLE};font-style:italic;font-size:12px">'
            f"{_html_mod.escape(msg)}</span>"
        )

    rows = "".join(
        row_tpl.format(
            label=s.label,
            ne=s.n_electrons,
            nb=s.n_basis if s.n_basis is not None else "—",
            t=s.elapsed_s,
            status=_cal_status_text(s.status),
            detail=_err_detail(s),
        )
        for s in steps_so_far
    )
    if in_flight_step is not None:
        rows += row_tpl.format(
            label=in_flight_step["label"],
            ne=in_flight_step.get("n_electrons", "—"),
            nb=in_flight_step.get("n_basis", "—") or "—",
            t=in_flight_step.get("elapsed_s", 0.0),
            status=_cal_status_text("running"),
            detail="",
        )

    n_done = sum(1 for s in steps_so_far if s.status == "ok")
    summary = f"Completed {n_done} / {total} steps."
    return (
        '<div style="margin-top:8px">'
        f'<p style="font-size:13px;color:{_theme.css.TEXT_BODY};margin:0 0 6px">{summary}</p>'
        '<table style="border-collapse:collapse">'
        "<tr>"
        '<th style="padding:2px 12px 2px 0;font-size:12px;text-align:left">Calculation</th>'
        '<th style="padding:2px 8px 2px 0;font-size:12px;text-align:right">e⁻</th>'
        '<th style="padding:2px 8px 2px 0;font-size:12px;text-align:right">Basis fns</th>'
        '<th style="padding:2px 8px 2px 0;font-size:12px;text-align:right">Wall time</th>'
        '<th style="padding:2px 0;font-size:12px">Status</th>'
        "</tr>"
        f"{rows}</table></div>"
    )


def do_calibration(app: Any, *, pyscf_available: bool) -> None:
    """Run calibration suite and render calibration summary table.

    Fixes shipped 2026-05-25:

    - Wraps the whole run in ``_activity_begin/_end`` so the toolbar
      activity badge stops reading "Idle" while calibration is busy.
    - Per-step ``progress_cb`` writes a multi-line status block (live
      tail of the per-step PySCF / SCF log) so the user can see where
      a slow step is rather than guess whether it froze.
    - Table rows render incrementally (after each step completes)
      instead of all at once at end-of-run.
    - The live-message line is ALWAYS present (transparent placeholder
      when there's no message yet) so the accordion height doesn't
      flicker between one-line and two-line states.
    """
    from quantui.benchmarks import run_calibration

    mode = app._cal_mode_toggle.value
    # Total-step count comes via the ``total`` arg of the ``_progress``
    # callback; no need to compute it locally. (The earlier draft pulled
    # it from ``_MODE_TO_SUITE`` but never used it — ruff F841.)

    # No automatic timeout — the user controls long-running steps via
    # the Skip button (added after a near-finishing benzene B3LYP/6-31G*
    # freq got cut off at the old 1800 s tier-4 cap). If they walk away
    # from a runaway calc, the Stop button is still available. Headless
    # callers that genuinely want a wall-clock cap can pass
    # timeout_per_step explicitly.
    timeout_per_step: Optional[float] = None

    # Keep the toolbar activity badge red for the
    # duration of the calibration so the user knows the kernel is busy.
    app._activity_begin(f"Calibrating ({mode})…", kind="compute")

    # Per-step buffer of completed steps for incremental table rendering.
    # Steps accumulate here as soon as each one finishes.
    _completed_steps: list = []
    # Buffer for the currently-running step so we can show a "running"
    # row at the bottom of the table while it's in-flight.
    _in_flight: dict = {}

    def _progress(
        step_n: int,
        total: int,
        label: str,
        status: str,
        elapsed: float,
        *,
        live_message: Optional[str] = None,
        step: Any = None,
    ) -> None:
        """Per-step progress callback.

        Three call modes:
        - Live-tick: status is "running"; ``step`` is None. Updates
          the step label and shows an "in flight" row at the bottom
          of the table.
        - Step-finish: status is one of ok/timed_out/stopped/error;
          ``step`` is the completed ``BenchmarkStep``. Appends to the
          completed-steps buffer + re-renders the table.
        """
        icon = {
            "ok": "✓",
            "timed_out": "⏱",
            "stopped": "■",
            "error": "✗",
            "running": "▶",
        }.get(status, "?")
        if status != "running":
            app._cal_progress.value = step_n
            if step is not None:
                _completed_steps.append(step)
        # ALWAYS render two lines so the accordion height doesn't
        # flip-flop. Empty live-message becomes a transparent dot to
        # preserve the line-height.
        live_line_text = live_message if live_message else "."
        live_line_color = _theme.css.TEXT_SLATE if live_message else "transparent"
        app._cal_step_label.value = (
            f'<span style="font-size:12px;color:{_theme.css.TEXT_SLATE_DARK}">'
            f"Step {step_n} / {total} — {label} "
            f"[{icon} {elapsed:.1f} s]</span>"
            f'<br><span style="font-size:12px;color:{live_line_color}">'
            f"{live_line_text}</span>"
        )

        # Refresh in-flight buffer + the table snapshot.
        if status == "running":
            # Pull electron-count / basis from the active suite entry so
            # the in-flight row has the same columns as completed rows.
            _in_flight.update(label=label, elapsed_s=elapsed)
            app._cal_results_html.value = _cal_table_html(
                _completed_steps, total, in_flight_step=_in_flight or None
            )
        else:
            _in_flight.clear()
            app._cal_results_html.value = _cal_table_html(_completed_steps, total)

    # Every exit resets the panel and releases Run: an exception from
    # run_calibration used to leave the panel disabled on "Starting…" for
    # the rest of the session (audit APP-13).
    try:
        result = run_calibration(
            progress_cb=_progress,
            stop_event=app._cal_stop_event,
            timeout_per_step=timeout_per_step,
            mode=mode,
            skip_event=app._cal_skip_event,
        )
        # Belt-and-suspenders: re-render the table from the canonical
        # ``result.steps`` in case any per-step callback was dropped
        # (e.g. transient widget-update exception). The progress
        # callback should have already kept _completed_steps in sync.
        app._cal_results_html.value = _cal_table_html(
            list(result.steps), result.n_total
        )
        app._cal_step_label.value = (
            f'<span style="font-size:12px;color:{_theme.css.ACCENT_SUCCESS}"><b>Calibration complete.</b> '
            "Time estimates are now active.</span>"
            '<br><span style="font-size:12px;color:transparent">.</span>'
            if result.n_completed > 0
            else (
                _theme.status_html("error", "No steps completed.", font_size="12px")
                + '<br><span style="font-size:12px;color:transparent">.</span>'
            )
        )
    except Exception as exc:  # noqa: BLE001 — shown in the panel
        logger.exception("Calibration failed")
        app._cal_step_label.value = (
            f'<span style="font-size:12px;color:{_theme.css.ACCENT_ERROR}"><b>Calibration failed:</b> '
            f"{html.escape(f'{type(exc).__name__}: {exc}')}</span>"
            '<br><span style="font-size:12px;color:transparent">.</span>'
        )
    finally:
        app._cal_running = False
        try:
            app._activity_end(kind="compute")
        except Exception:  # noqa: BLE001 — teardown is best-effort
            pass
        app._cal_stop_btn.layout.display = "none"
        app._cal_skip_btn.layout.display = "none"
        app._cal_run_btn.disabled = not pyscf_available
        app._cal_mode_toggle.disabled = False
        if not getattr(app, "_calc_running", False):
            app.run_btn.disabled = getattr(app, "_molecule", None) is None
    try:
        app._refresh_perf_stats()
    except Exception:  # noqa: BLE001 — stats refresh is cosmetic
        logger.debug("perf stats refresh failed after calibration", exc_info=True)


def update_notes(app: Any, change: Any = None) -> None:
    """Refresh the method / basis descriptor cards + open-shell hint.

    Replaces the old inline educational-notes text block. The cards
    describe the *method* and *basis* themselves, so — unlike the old notes —
    they refresh independently of whether a molecule is loaded. The open-shell
    hint (restored from the old notes) appears only when multiplicity > 1.
    """
    try:
        from quantui.descriptor_cards import basis_card_html, method_card_html

        app._method_card_html.value = method_card_html(app.method_dd.value)
        app._basis_card_html.value = basis_card_html(app.basis_dd.value)
    except Exception:
        pass
    _update_open_shell_hint(app)


def _update_open_shell_hint(app: Any) -> None:
    """Show/hide the open-shell (multiplicity > 1 → UHF) guidance hint."""
    try:
        mult = int(app.mult_si.value)
    except Exception:
        mult = 1
    if mult <= 1:
        app._open_shell_hint.value = ""
        app._open_shell_hint.layout.display = "none"
        return
    n_unpaired = mult - 1
    plural = "s" if n_unpaired != 1 else ""
    if app.method_dd.value.upper() == "RHF":
        # Actionable: RHF is the one method that will misbehave for open-shell.
        app._open_shell_hint.value = (
            f'<span style="font-size:12px;color:{_theme.css.ACCENT_WARNING}">'
            f"⚠ Open-shell: {n_unpaired} unpaired electron{plural} "
            f"(multiplicity {mult}). RHF assumes all electrons are paired — "
            "switch to <b>UHF</b> (or a DFT method) for this system.</span>"
        )
    else:
        # Informational: UHF / DFT already handle open-shell correctly.
        app._open_shell_hint.value = (
            f'<span style="font-size:12px;color:{_theme.css.TEXT_SLATE}">'
            f"Open-shell: {n_unpaired} unpaired electron{plural} "
            f"(multiplicity {mult}) — running unrestricted.</span>"
        )
    app._open_shell_hint.layout.display = ""


#: Calculate-tab dropdown label → the key used in perf records, saved
#: results, and checkpoint identities. One mapping, so the estimator and the
#: checkpoint layer can never disagree about what calculation is configured.
_CALC_TYPE_KEYS: Dict[str, str] = {
    "Single Point": "single_point",
    "Geometry Opt": "geometry_opt",
    "Transition State": "transition_state",
    "IRC": "irc",
    "Frequency": "frequency",
    "UV-Vis (TD-DFT)": "tddft",
    "NMR Shielding": "nmr",
    "PES Scan": "pes_scan",
    "Reorganization Energy": "reorganization_energy",
}


# Calculate-tab labels whose solvent box is live (one source: the batch
# worker's set, which includes Transition State).
def _solvent_supported_labels() -> frozenset:
    from quantui.backends.batch_input import SOLVENT_CALC_TYPES

    return frozenset(
        label for label, key in _CALC_TYPE_KEYS.items() if key in SOLVENT_CALC_TYPES
    )


_SOLVENT_SUPPORTED_CALC_TYPES = _solvent_supported_labels()


def calc_type_key(app: Any) -> str:
    """Return the canonical calc-type key for the current dropdown selection."""
    return _CALC_TYPE_KEYS.get(app.calc_type_dd.value, "single_point")


def update_estimate(app: Any, *, calc_log_mod: Any, change: Any = None) -> None:
    """Refresh runtime estimate text from the performance model."""
    if app._molecule is None:
        app.perf_estimate_html.value = ""
        refresh_resume_notice(app)
        return
    try:
        calc_type = calc_type_key(app)
        n_basis = calc_log_mod.count_basis_functions(
            app._molecule.atoms, app.basis_dd.value
        )
        # Predict the device the upcoming run will use so
        # the estimator can partition history by GPU vs CPU. The method
        # also matters — gpu4pyscf doesn't support CCSD(T), so even on a
        # GPU machine that calc will run CPU-side.
        _predicted_gpu_used: Optional[bool] = None
        try:
            from quantui.gpu_offload import (
                _GPU_UNSUPPORTED_METHODS as _GPU_NO,
            )
            from quantui.gpu_offload import (
                is_gpu_available,
            )

            _gpu_avail, _ = is_gpu_available()
            if _gpu_avail and app.method_dd.value.upper() not in _GPU_NO:
                _predicted_gpu_used = True
            else:
                _predicted_gpu_used = False
        except Exception:  # noqa: BLE001 — fall back to device-agnostic prediction
            _predicted_gpu_used = None

        # Predict the density-fitting choice the same way, so the
        # estimate is drawn from the fitted / unfitted pool the run will land
        # in. Post-HF references are never fitted (see session_calc).
        _predicted_density_fit: Optional[bool] = None
        try:
            if app.method_dd.value.upper() in ("MP2", "CCSD", "CCSD(T)"):
                _predicted_density_fit = False
            else:
                _predicted_density_fit = bool(app._user_settings.compute.density_fit)
        except Exception:  # noqa: BLE001 — fall back to fit-agnostic prediction
            _predicted_density_fit = None

        est = calc_log_mod.estimate_time(
            n_atoms=len(app._molecule.atoms),
            n_electrons=app._molecule.get_electron_count(),
            method=app.method_dd.value,
            basis=app.basis_dd.value,
            n_basis=n_basis,
            calc_type=calc_type,
            gpu_used=_predicted_gpu_used,
            source="app",
            density_fit=_predicted_density_fit,
            engine=getattr(app, "_engine_id", None),
        )
        app.perf_estimate_html.value = calc_log_mod.format_estimate(est)
    except Exception:
        app.perf_estimate_html.value = ""
    # Same triggers as the estimate — molecule, method, basis, calc type —
    # so the offer can never describe a calculation the user has moved on from.
    refresh_resume_notice(app)


def checkpoint_identity(app: Any) -> Any:
    """Return the :class:`CalcIdentity` for the calculation as configured.

    ``None`` when there is no molecule yet, or when the checkpoint module is
    unavailable for any reason — callers treat that as "no checkpointing",
    which is a working app, just without resume.
    """
    try:
        from quantui.checkpoint import CalcIdentity

        molecule = getattr(app, "_molecule", None)
        if molecule is None:
            return None
        _ct = calc_type_key(app)
        extra: tuple = ()
        if _ct == "pes_scan":
            # calc_type="pes_scan" alone doesn't distinguish a
            # bond scan from an angle/dihedral scan, or which atoms it
            # scans, so two different scan configurations of the same
            # molecule/method/basis used to collide on the same
            # resume_key.
            try:
                extra = (
                    str(app._scan_type_dd.value),
                    str(app._scan_atom1.value),
                    str(app._scan_atom2.value),
                    str(app._scan_atom3.value),
                    str(app._scan_atom4.value),
                )
            except Exception:  # noqa: BLE001 — checkpointing is never load-bearing
                extra = ()
            try:
                from quantui.app_pes2d import scan2d_enabled, scan2d_identity_extra

                if scan2d_enabled(app):
                    # A 2-D grid must never resume a 1-D scan, or another grid.
                    extra = extra + scan2d_identity_extra(app)
            except Exception:  # noqa: BLE001 — checkpointing is never load-bearing
                pass
        # Frozen atoms change the optimization path, so a constrained run
        # must not resume an unconstrained one (or another constraint set).
        if _ct == "geometry_opt":
            try:
                _frozen = frozen_atom_indices(app)
            except ValueError:
                _frozen = []
            if _frozen:
                extra = extra + ("frozen=" + ",".join(map(str, _frozen)),)
        # A solvated run must never resume a gas-phase checkpoint (or the
        # reverse): optimization steps and IR displacements depend on it.
        try:
            if app.solvent_cb.value and app.solvent_dd.value:
                extra = extra + (f"solvent={app.solvent_dd.value}",)
        except AttributeError:
            pass
        return CalcIdentity.from_molecule(
            molecule,
            calc_type=_ct,
            method=app.method_dd.value,
            basis=app.basis_dd.value,
            extra=extra,
        )
    except Exception:  # noqa: BLE001 — checkpointing is never load-bearing
        return None


def refresh_resume_notice(app: Any) -> None:
    """Show or hide the resume offer for the currently-configured calculation.

    The offer appears only when there is genuinely banked work to continue,
    and says how much: "8 of 20 scan points already computed" is actionable in
    a way that a bare "Resume?" is not.
    """
    notice = getattr(app, "_resume_notice_html", None)
    checkbox = getattr(app, "_resume_cb", None)
    if notice is None or checkbox is None:
        return

    def _hide() -> None:
        notice.value = ""
        notice.layout.display = "none"
        checkbox.layout.display = "none"

    try:
        from quantui.checkpoint import find_resumable

        identity = checkpoint_identity(app)
        if identity is None:
            _hide()
            return
        ckpt = find_resumable(identity)
        if ckpt is None:
            _hide()
            return
        state = ckpt.resumable_state() or {}
        detail = _resume_detail(ckpt, state)
        notice.value = (
            f'<span style="font-size:12px;color:{_theme.css.TEXT_SLATE}">'
            "♻ An interrupted run of this exact calculation was found"
            f"{detail}.</span>"
        )
        notice.layout.display = "block"
        checkbox.layout.display = "block"
    except Exception:  # noqa: BLE001 — never let this break the Calculate tab
        _hide()


#: Inverse of ``_CALC_TYPE_KEYS`` — a stored calc-type key back to the label
#: the Calculate-tab dropdown actually uses. Derived rather than written out
#: twice, so the two can never drift apart.
_CALC_TYPE_LABELS: Dict[str, str] = {v: k for k, v in _CALC_TYPE_KEYS.items()}


def _age_phrase(updated_at: Any) -> str:
    """Return "2 days ago" / "20 minutes ago" for a stored timestamp."""
    try:
        seconds = time.time() - float(updated_at)
    except (TypeError, ValueError):
        return ""
    if seconds < 90:
        return "just now"
    if seconds < 5400:
        return f"{int(seconds // 60)} minutes ago"
    if seconds < 172800:
        hours = int(seconds // 3600)
        return f"{hours} hour{'s' if hours != 1 else ''} ago"
    return f"{int(seconds // 86400)} days ago"


def _resume_entry_label(state: dict) -> str:
    """One-line dropdown label for an unfinished run."""
    from quantui.checkpoint import _CALC_TYPE_TITLES

    formula = _formula_from_symbols(state.get("atom_symbols") or [])
    calc = _CALC_TYPE_TITLES.get(
        str(state.get("calc_type")), str(state.get("calc_type") or "?")
    )
    theory = f"{state.get('method', '?')}/{state.get('basis', '?')}"
    age = _age_phrase(state.get("updated_at"))
    return f"{formula} · {calc} · {theory}" + (f" · {age}" if age else "")


def _formula_from_symbols(symbols: Any) -> str:
    """Hill-notation formula from a list of element symbols, ``"?"`` if empty."""
    from .connectivity import hill_formula

    symbols = [str(s) for s in symbols]
    return hill_formula(symbols) if symbols else "?"


def refresh_resume_list(app: Any) -> None:
    """Rebuild the History tab's list of unfinished calculations.

    Deliberately independent of what is configured on the Calculate tab: this
    is the path that works after a restart, when the user no longer remembers
    the settings that would make the targeted offer appear.
    """
    box = getattr(app, "_resume_list_box", None)
    dropdown = getattr(app, "_resume_list_dd", None)
    if box is None or dropdown is None:
        return
    try:
        from quantui.checkpoint import resumable_checkpoints

        entries = resumable_checkpoints()
    except Exception:  # noqa: BLE001 — never break the History tab
        entries = []

    app._resume_entries = {str(e["dir"]): e for e in entries}
    if not entries:
        box.layout.display = "none"
        dropdown.options = [("(none)", "")]
        dropdown.value = ""
        describe_resume_entry(app)
        return

    previous = dropdown.value
    dropdown.options = [(_resume_entry_label(e), str(e["dir"])) for e in entries]
    # Keep the user's selection across a refresh when it still exists —
    # a refresh fires after every run, and silently jumping to a different
    # entry would be a good way to discard the wrong checkpoint.
    dropdown.value = (
        previous if previous in app._resume_entries else str(entries[0]["dir"])
    )
    box.layout.display = "block"
    describe_resume_entry(app)


def describe_resume_entry(app: Any, _change: Any = None) -> None:
    """Describe the selected unfinished run beneath the dropdown."""
    html = getattr(app, "_resume_list_html", None)
    restore_btn = getattr(app, "_resume_restore_btn", None)
    if html is None:
        return
    state = (getattr(app, "_resume_entries", None) or {}).get(
        getattr(app, "_resume_list_dd", None) and app._resume_list_dd.value
    )
    if not state:
        html.value = ""
        return

    from quantui.checkpoint import restorable_molecule_spec

    points = int(state.get("n_points") or 0)
    total = state.get("total_points")
    if points:
        done = f"{points}{f' of {total}' if total else ''} scan point"
        done += "s" if points != 1 else ""
        done += " computed"
    else:
        steps = state.get("steps_done")
        done = (
            f"{steps} optimizer step{'s' if steps != 1 else ''} completed"
            if isinstance(steps, int) and steps > 0
            else "partial progress saved"
        )

    spec = restorable_molecule_spec(state)
    if spec is None:
        # Listable but not restorable. Say so rather than offering a button
        # that cannot work.
        note = (
            " — this checkpoint has no stored geometry, so its settings "
            "cannot be loaded automatically."
        )
        if restore_btn is not None:
            restore_btn.disabled = True
    else:
        note = ""
        if restore_btn is not None:
            restore_btn.disabled = False

    html.value = (
        f'<span style="font-size:12px;color:{_theme.css.TEXT_SLATE}">{done}'
        f"; charge {state.get('charge', 0)}, multiplicity "
        f"{state.get('multiplicity', 1)}.{note}</span>"
    )


def restore_resume_entry(app: Any) -> bool:
    """Put the selected checkpoint's molecule and settings back on Calculate.

    Returns ``True`` when the settings were applied. Restoring deliberately
    stops there rather than starting the run: the user should see what they
    are about to continue, and the existing resume offer above the Run button
    is what confirms the checkpoint was recognised.
    """
    state = (getattr(app, "_resume_entries", None) or {}).get(
        getattr(app, "_resume_list_dd", None) and app._resume_list_dd.value
    )
    if not state:
        return False

    from quantui.checkpoint import restorable_molecule_spec
    from quantui.molecule import Molecule

    spec = restorable_molecule_spec(state)
    if spec is None:
        return False

    molecule = Molecule(
        atoms=spec["atoms"],
        coordinates=spec["coordinates"],
        charge=spec["charge"],
        multiplicity=spec["multiplicity"],
    )

    # Order matters. The molecule goes first because the dropdown observers
    # refresh the estimate and the resume offer, and both need a molecule to
    # say anything useful. Charge/multiplicity are set alongside so the
    # identity that gets rebuilt matches the stored one exactly — they are
    # part of the resume key.
    app._set_molecule(molecule, label="checkpoint restore")
    _assign_widget_value(getattr(app, "charge_si", None), spec["charge"])
    _assign_widget_value(getattr(app, "mult_si", None), spec["multiplicity"])

    label = _CALC_TYPE_LABELS.get(str(state.get("calc_type")))
    if label is not None:
        _assign_widget_value(app.calc_type_dd, label)
    _assign_widget_value(app.method_dd, state.get("method"))
    _assign_widget_value(app.basis_dd, state.get("basis"))
    _restore_calc_settings(app, state.get("settings") or {})

    refresh_resume_notice(app)
    return True


def _restore_calc_settings(app: Any, settings: dict) -> None:
    """Apply stored calc-type-specific widget values (PES scan geometry)."""
    for key, attr in (
        ("scan_type", "_scan_type_dd"),
        ("scan_atom1", "_scan_atom1"),
        ("scan_atom2", "_scan_atom2"),
        ("scan_atom3", "_scan_atom3"),
        ("scan_atom4", "_scan_atom4"),
        ("scan_start", "_scan_start"),
        ("scan_stop", "_scan_stop"),
        ("scan_steps", "_scan_steps"),
        ("scan_grid", "_scan_grid_dd"),
        ("scan_around_margin", "_scan_around_margin"),
    ):
        if key in settings:
            _assign_widget_value(getattr(app, attr, None), settings[key])
    try:
        from quantui.app_pes2d import restore_scan2d_settings

        restore_scan2d_settings(app, settings)
    except Exception as exc:  # noqa: BLE001 — a partial restore still helps
        from quantui import calc_log as _calc_log_mod

        _calc_log_mod.log_event(
            "scan2d_restore_failed", f"{type(exc).__name__}: {exc}"[:200]
        )


def _assign_widget_value(widget: Any, value: Any) -> None:
    """Set ``widget.value``, ignoring anything the widget won't accept.

    A stored method or basis may no longer be among a dropdown's options —
    after an upgrade, say. Skipping it leaves the rest of the restore intact
    and the resume offer simply won't appear, which is the honest outcome.
    """
    if widget is None or value is None:
        return
    try:
        widget.value = value
    except Exception:  # noqa: BLE001 — a rejected value must not abort a restore
        pass


def _resume_detail(ckpt: Any, state: dict) -> str:
    """Return a short " — N points already computed" clause, or ``""``."""
    try:
        points = len(ckpt.completed_points())
        if points:
            total = state.get("total_points")
            of_total = f" of {total}" if total else ""
            return (
                f" — {points}{of_total} scan point"
                f"{'s' if points != 1 else ''} already computed"
            )
        steps = state.get("steps_done")
        if isinstance(steps, int) and steps > 0:
            return f" — {steps} optimizer step{'s' if steps != 1 else ''} already done"
    except Exception:  # noqa: BLE001 — a missing detail is not worth an error
        pass
    return ""


def _crystal_history_entries() -> list[dict[str, Any]]:
    """History entries for the crystal runs in ``<results>/crystals`` (QE.7b).

    Same keys as the molecular entries built in ``refresh_results_browser``;
    ``calc_type`` is ``"crystal"`` so the facet chip and the Analysis
    registry can tell them apart.
    """
    from quantui.app_formatters import formula_unicode, friendly_timestamp
    from quantui.app_history import entry_date

    try:
        from quantui.periodic.history import history_view, list_periodic_results
    except Exception:  # noqa: BLE001 — History must work without the QE code
        return []
    out: list[dict[str, Any]] = []
    for d in list_periodic_results():
        try:
            data = json.loads((d / "result.json").read_text(encoding="utf-8"))
            view = history_view(data, d)
        except Exception:  # noqa: BLE001 — one bad folder must not hide the rest
            logger.debug("skip crystal result %s", d, exc_info=True)
            continue
        ts = view["timestamp"]
        slurm = "[SLURM] " if data.get("execution_backend") == "slurm" else ""
        name = f" ({view['name']})" if view["name"] else ""
        label = (
            f"{friendly_timestamp(ts)}  ·  [{view['badge']}]  {slurm}"
            f"{formula_unicode(view['formula'])}{name}  "
            f"{view['method']}/{view['basis']}"
        )
        out.append(
            {
                "path": str(d),
                "label": label,
                "calc_type": view["calc_type"],
                "formula": view["formula"],
                "name": view["name"],
                "method": view["method"],
                "basis": view["basis"],
                "timestamp": ts,
                "date": entry_date(ts),
                "converged": view["converged"],
            }
        )
    return out


def refresh_results_browser(app: Any) -> None:
    """Refresh the History dropdown with saved result directories.

    Prepends a
    ``"(select a calculation to view)"`` placeholder so the dropdown
    opens in an explicit "no calc loaded yet" state. Without the
    placeholder, ipywidgets auto-selected the most-recent entry as the
    dropdown's ``value`` — visually implying the calc was loaded when
    actually the user still has to click "View Results" / "View
    Analysis" to populate the rest of the UI. The ``value`` observer
    fires when options are reassigned (the result card *is* shown),
    but no calc state is loaded into the app until the explicit
    button-click, which mismatched user expectation.

    The placeholder is always at index 0 of ``options`` so the
    Dropdown widget's value-preservation behaviour kicks in: a
    previously-picked real result survives a refresh, but the initial
    render shows the placeholder.
    """
    try:
        from quantui import list_results, load_result
    except ImportError:
        return
    from quantui.app_formatters import (
        display_formula,
        formula_unicode,
        friendly_timestamp,
        slurm_history_marker,
    )
    from quantui.app_history import (
        apply_history_filter,
        entry_date,
        refresh_history_facet_options,
    )
    from quantui.utils import path_html

    app.results_path_lbl.value = (
        f'<span style="font-size:13px;color:{_theme.css.TEXT_SLATE}">'
        f"{path_html(app._get_results_dir())}</span>"
    )
    dirs = list_results()
    crystal_entries = _crystal_history_entries()
    if not dirs and not crystal_entries:
        app._history_entries = []
        app.past_dd.options = [("(no saved results)", "")]
        return
    # Build the entry cache once. Each entry keeps both the display label and
    # the parsed facet keys so History filtering never re-reads disk.
    entries: list[dict[str, Any]] = []
    for d in dirs:
        try:
            data = load_result(d)
            ts = data.get("timestamp", d.name)
            calc_type = data.get("calc_type", "")
            calc_badge = _calc_type_badge(calc_type)
            # Calibration-produced results get a 🔧 marker so the user
            # can tell them apart from user-initiated calcs. The marker
            # comes from result.json's ``calibration_run_id`` extras field
            # written by the worker.
            calib_marker = "[calibration] " if data.get("calibration_run_id") else ""
            # SLURM batch results carry job id + attempt.
            slurm_marker = slurm_history_marker(data)
            formula = display_formula(data.get("formula", "?"))
            method = data.get("method", "?")
            basis = data.get("basis", "?")
            label = (
                f"{friendly_timestamp(ts)}  ·  [{calc_badge}]  "
                f"{calib_marker}{slurm_marker}{formula_unicode(formula)}  "
                f"{method}/{basis}"
            )
            entries.append(
                {
                    "path": str(d),
                    "label": label,
                    "calc_type": calc_type,
                    "formula": formula,
                    "name": data.get("name", "") or data.get("molecule_name", ""),
                    "method": method,
                    "basis": basis,
                    "timestamp": ts,
                    "date": entry_date(ts),
                    "converged": bool(data.get("converged", False)),
                }
            )
        except Exception:
            pass
    # Crystal runs (QE.7b) live in <results>/crystals/; merge them in date order.
    if crystal_entries:
        entries.extend(crystal_entries)
        entries.sort(key=lambda e: str(e.get("timestamp") or ""), reverse=True)
    # If every load_result call was silently swallowed above, fall back to the
    # empty-list message.
    if not entries:
        app._history_entries = []
        app.past_dd.options = [("(no saved results)", "")]
        return
    app._history_entries = entries
    # Repopulate facet dropdowns + apply the current filter as one atomic step
    # so the option/value churn doesn't fire a filter pass per widget.
    app._history_filter_suspend = True
    try:
        refresh_history_facet_options(app, entries)
    finally:
        app._history_filter_suspend = False
    apply_history_filter(app)
    if app.calc_type_dd.value == "Frequency":
        app._refresh_freq_seed_options()


def _comparison_chart_html(summaries: Any, *, app: Any = None) -> str:
    """The comparison chart as an in-app Plotly figure ("" on failure).

    ΔE (kJ/mol) relative to the first result plus the HOMO–LUMO gap, in the
    current theme's colours, rendered through ``plotly_embed.figure_html``
    (DEC-010). It replaced a white matplotlib PNG of absolute energies
    (UX-18).
    """
    try:
        from quantui.comparison import plot_comparison_plotly
        from quantui.plotly_embed import figure_html

        palette_id = str(
            getattr(getattr(app, "theme_btn", None), "value", "") or "Dark"
        )
        palette = _theme.get_palette(palette_id)
        tc = _theme.plotly_colors(palette_id)
        fig = plot_comparison_plotly(
            summaries,
            reference_index=0,
            bar_color=palette.accent_info,
            gap_color=palette.accent_purple,
            font_color=tc["font_color"],
            grid_color=tc["grid_color"],
            axis_color=tc["axis_line_color"],
        )
        body = figure_html(fig, config={"displaylogo": False, "responsive": True})
    except Exception as exc:  # noqa: BLE001 — chart is optional; the table is shown
        logger.warning("comparison chart failed: %s", exc)
        return ""
    return (
        '<div class="quantui-compare-chart" style="max-width:900px;margin:10px 0" '
        f'aria-label="Comparison chart">{body}</div>'
    )


def refresh_comparison(app: Any) -> None:
    """Refresh in-session comparison output from accumulated results."""
    from quantui import comparison_table_html, summary_from_session_result

    app.comparison_output.clear_output(wait=True)
    if not app._results:
        return
    summaries = [summary_from_session_result(r) for r in app._results]
    with app.comparison_output:
        display(HTML(comparison_table_html(summaries, reference_index=0)))
        if len(summaries) > 1:
            _chart = _comparison_chart_html(summaries, app=app)
            if _chart:
                display(HTML(_chart))


def populate_compare_list(app: Any) -> None:
    """Populate the Compare tab selector with saved result entries."""
    from quantui.app_formatters import display_formula, friendly_timestamp
    from quantui.results_storage import list_results, load_result

    dirs = list_results()
    crystal_entries = _crystal_history_entries()
    if not dirs and not crystal_entries:
        app.compare_select.options = []
        app.compare_btn.disabled = True
        sync_compare_controls(app)
        return
    options = []
    for d in dirs:
        try:
            data = load_result(d)
            ts = data.get("timestamp", d.name[:19])
            calc_badge = _calc_type_badge(data.get("calc_type", ""))
            label = (
                f"{friendly_timestamp(ts)}  ·  [{calc_badge}]  "
                f"{display_formula(data.get('formula', '?'))}  "
                f"{data.get('method', '?')}/{data.get('basis', '?')}"
            )
            options.append((label, str(d)))
        except Exception:
            options.append((d.name, str(d)))
    if crystal_entries:
        # Crystal runs (QE.7b) are merged in by date: the option labels start
        # with the same friendly timestamp, so sort on the folder timestamps.
        stamped = [(Path(opt[1]).name[:26], opt) for opt in options]
        stamped += [(e["timestamp"], (e["label"], e["path"])) for e in crystal_entries]
        stamped.sort(key=lambda t: t[0], reverse=True)
        options = [opt for _ts, opt in stamped]
    app.compare_select.options = options
    app.compare_btn.disabled = False
    sync_compare_controls(app)
