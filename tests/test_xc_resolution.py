"""Tests for the session-55 xc-alias / D3-dispersion resolution helpers.

``resolve_xc()`` + ``maybe_apply_d3()`` are shared by every DFT entry point
(session_calc / freq_calc / tddft_calc / optimizer / nmr_calc / the
script-export template), so an aliased functional resolves the same way in
every workflow.

wB97X-D3(BJ) (DEC-038, replacing the original wB97X-D and its hand-coded
dispersion term) is built from parts: the wB97X-V XC functional with its
VV10 term switched off, plus Grimme D3 with Becke-Johnson damping. That is
exactly what PySCF's own ``wb97x-d3bj`` expands to; building it here routes
the D3 part through ``maybe_apply_d3``, so a missing pyscf-dispersion
backend is reported rather than failing the SCF.

All tests here are platform-independent. PySCF-gated round-trip tests
live in the other module suites that already gate on ``_PYSCF_AVAILABLE``.
"""

from __future__ import annotations

import pytest

from quantui.session_calc import (
    _NEEDS_D3,
    _XC_ALIAS,
    maybe_apply_d3,
    needs_d3,
    resolve_xc,
)

# =====================================================================
# resolve_xc — the core mapping
# =====================================================================


class TestResolveXc:
    def test_wb97x_d3bj_resolves_to_wb97x_v(self):
        # The XC part of wB97X-D3(BJ) is wB97X-V's (VV10 is switched off in
        # maybe_apply_d3).
        assert resolve_xc("wB97X-D3(BJ)") == "wb97x-v"

    def test_wb97x_d3bj_case_insensitive(self):
        for spelling in ("wB97X-D3(BJ)", "WB97X-D3(BJ)", "wb97x-d3(bj)"):
            assert resolve_xc(spelling) == "wb97x-v"

    def test_original_wb97x_d_is_no_longer_offered(self):
        from quantui.config import SUPPORTED_METHODS

        assert "wB97X-D" not in SUPPORTED_METHODS
        assert "wB97X-D3(BJ)" in SUPPORTED_METHODS

    def test_pbe_d3_resolves_to_bare_pbe(self):
        # PBE-D3 is the long-standing pattern this fix mirrors.
        assert resolve_xc("PBE-D3") == "pbe"

    def test_m06_l_aliased(self):
        assert resolve_xc("M06-L") == "m06l"

    def test_cam_b3lyp_aliased(self):
        assert resolve_xc("CAM-B3LYP") == "camb3lyp"

    def test_unaliased_methods_pass_through(self):
        # B3LYP, PBE0, M06-2X, HSE06 — PySCF accepts them as-is.
        for method in ("B3LYP", "PBE0", "M06-2X", "HSE06", "PBE", "B3PW91"):
            assert resolve_xc(method) == method

    def test_unknown_method_passes_through(self):
        # Forward-compat: a new method not in the table returns unchanged
        # so PySCF gets to decide whether to accept it.
        assert resolve_xc("FUTURE-METHOD") == "FUTURE-METHOD"


# =====================================================================
# needs_d3 — gates external dispersion wrapping
# =====================================================================


class TestNeedsD3:
    def test_wb97x_d3bj_needs_d3(self):
        assert needs_d3("wB97X-D3(BJ)") is True

    def test_pbe_d3_needs_d3(self):
        assert needs_d3("PBE-D3") is True

    def test_case_insensitive(self):
        assert needs_d3("WB97X-D3(BJ)") is True
        assert needs_d3("pbe-d3") is True

    def test_dispersion_free_methods_dont_need_d3(self):
        for method in ("RHF", "UHF", "B3LYP", "PBE0", "M06-2X", "HSE06"):
            assert needs_d3(method) is False

    def test_unknown_method_doesnt_need_d3(self):
        # Default: only methods explicitly in _NEEDS_D3 get the wrap.
        assert needs_d3("FUTURE-METHOD") is False


# =====================================================================
# maybe_apply_d3 — graceful degradation when dftd3 unavailable
# =====================================================================


class _FakeMf:
    """Stand-in for a PySCF mf object — just needs to be identity-comparable."""

    def __init__(self, label):
        self.label = label


class TestMaybeApplyD3:
    """AUDIT F04 — maybe_apply_d3 now returns (mf, dispersion_applied) so
    callers can record whether a D3-requiring result is actually missing
    its dispersion correction, instead of silently keeping the original
    method label on an uncorrected result."""

    def test_no_d3_method_returns_mf_unchanged_and_none_flag(self):
        mf = _FakeMf("B3LYP")
        result_mf, dispersion_applied = maybe_apply_d3(mf, "B3LYP")
        assert result_mf is mf
        assert dispersion_applied is None

    def test_wb97x_d3bj_gets_d3bj_and_no_vv10(self, monkeypatch):
        monkeypatch.setattr("quantui.session_calc._d3_backend", lambda: "dispersion")
        mf = _FakeMf("wB97X-D3(BJ)")
        result_mf, dispersion_applied = maybe_apply_d3(mf, "wB97X-D3(BJ)")
        assert result_mf is mf
        assert dispersion_applied is True
        assert mf.disp == "d3bj"
        assert mf.nlc is False

    def test_wb97x_d3bj_without_backend_still_drops_vv10(self, monkeypatch):
        monkeypatch.setattr("quantui.session_calc._d3_backend", lambda: None)
        mf = _FakeMf("wB97X-D3(BJ)")
        _, dispersion_applied = maybe_apply_d3(mf, "wB97X-D3(BJ)")
        assert dispersion_applied is False
        assert mf.nlc is False
        assert not hasattr(mf, "disp")

    def test_wb97x_d3bj_matches_pyscf_native_wb97x_d3bj(self):
        """QuantUI's assembled functional equals PySCF's own 'wb97x-d3bj'."""
        pytest.importorskip("pyscf.dispersion")
        from pyscf import dft, gto

        mol = gto.M(
            atom="O 0 0 0; H 0.757 0.587 0; H -0.757 0.587 0",
            basis="sto-3g",
            verbose=0,
        )
        ref = dft.RKS(mol)
        ref.xc = "wb97x-d3bj"
        e_ref = ref.kernel()
        mf = dft.RKS(mol)
        mf.xc = resolve_xc("wB97X-D3(BJ)")
        mf, applied = maybe_apply_d3(mf, "wB97X-D3(BJ)")
        assert applied is True
        assert mf.kernel() == pytest.approx(e_ref, abs=1e-8)
        assert mf.scf_summary["dispersion"] == pytest.approx(
            ref.scf_summary["dispersion"], abs=1e-10
        )
        assert mf.scf_summary["dispersion"] < 0

    def test_d3_method_without_backend_returns_mf_unchanged_and_false_flag(
        self, monkeypatch
    ):
        # No D3 backend installed (pyscf-dispersion missing, as on Windows
        # where PySCF isn't installable at all). The helper must return the
        # original mf, flagged dispersion_applied=False, without raising.
        monkeypatch.setattr("quantui.session_calc._d3_backend", lambda: None)
        mf = _FakeMf("PBE-D3")
        result_mf, dispersion_applied = maybe_apply_d3(mf, "PBE-D3")
        assert result_mf is mf
        assert dispersion_applied is False
        assert not hasattr(mf, "disp")

    def test_d3_warning_written_to_progress_stream(self, monkeypatch):
        import io

        monkeypatch.setattr("quantui.session_calc._d3_backend", lambda: None)
        stream = io.StringIO()
        maybe_apply_d3(_FakeMf("PBE-D3"), "PBE-D3", progress_stream=stream)
        out = stream.getvalue()
        # User must see the missing-dispersion warning.
        assert "without D3 correction" in out
        assert "PBE-D3" in out

    def test_d3_warning_logged_even_without_progress_stream(self, monkeypatch, caplog):
        # AUDIT F04: the optimizer path used to call maybe_apply_d3 with no
        # progress_stream at all, so a missing D3 backend gave NO warning
        # anywhere. It must now always be logged, stream or not.
        import logging

        monkeypatch.setattr("quantui.session_calc._d3_backend", lambda: None)
        with caplog.at_level(logging.WARNING, logger="quantui.session_calc"):
            maybe_apply_d3(_FakeMf("PBE-D3"), "PBE-D3")

        assert any(
            "without D3 correction" in rec.message for rec in caplog.records
        ), caplog.text

    def test_pyscf_dispersion_backend_sets_zero_damping_d3(self, monkeypatch):
        # "-D3" is Grimme's zero-damping D3 (Gaussian GD3), set through
        # PySCF's built-in mf.disp so gradients and Hessians include it.
        monkeypatch.setattr("quantui.session_calc._d3_backend", lambda: "dispersion")
        mf = _FakeMf("PBE-D3")
        result_mf, dispersion_applied = maybe_apply_d3(mf, "pbe-d3")
        assert result_mf is mf
        assert dispersion_applied is True
        assert mf.disp == "d3zero"


@pytest.mark.slow
class TestD3RealPySCF:
    """PBE-D3 actually lowers the energy by the D3 term (pyscf-dispersion)."""

    def test_pbe_d3_energy_includes_dispersion(self):
        pytest.importorskip("pyscf")
        pytest.importorskip("pyscf.dispersion")
        from pyscf import dft, gto
        from pyscf.scf import dispersion

        mol = gto.M(
            atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587;"
            "O 0 0 2.9; H 0 0.757 3.487; H 0 -0.757 3.487",
            basis="sto-3g",
            verbose=0,
        )
        plain = dft.RKS(mol)
        plain.xc = "pbe"
        e_plain = plain.kernel()

        mf = dft.RKS(mol)
        mf.xc = resolve_xc("PBE-D3")
        mf, applied = maybe_apply_d3(mf, "PBE-D3")
        e_d3 = mf.kernel()

        assert applied is True
        e_disp = dispersion.get_dispersion(mf)
        assert e_disp < 0
        assert e_d3 == pytest.approx(e_plain + e_disp, abs=1e-7)
        # Dispersion reaches the analytic gradient too (geometry opt path).
        assert mf.nuc_grad_method().kernel().shape == (6, 3)


# =====================================================================
# Coverage check — every DFT entry point uses the helpers
# =====================================================================


class _ReachedD3(BaseException):
    """Raised by the spy once an entry point reaches ``maybe_apply_d3``.

    A BaseException so the entry points' own ``except Exception`` rescue /
    fallback paths cannot swallow it; nothing after the SCF setup runs.
    """


try:
    import pyscf  # noqa: F401

    _PYSCF_AVAILABLE = True
except ImportError:
    _PYSCF_AVAILABLE = False


class TestEntryPointsUseHelpers:
    """The bug bit because freq_calc / tddft_calc / optimizer / nmr_calc
    bypassed the alias lookup (``mf.xc = method``). Behavioural (audit
    INFRA-19): each entry point is run with ``PBE-D3`` (a display name that
    is not a valid PySCF xc) and must hand ``maybe_apply_d3`` an SCF object
    whose ``xc`` is already ``resolve_xc("PBE-D3")``. The spy stops the run
    there, so no SCF is solved. These used to be ``inspect.getsource``
    string checks, which a dead copy of the call would also satisfy.
    """

    @pytest.fixture
    def spy(self, monkeypatch):
        import quantui.session_calc as sc

        calls = {"resolve": [], "d3": []}
        real_resolve = sc.resolve_xc

        def _resolve(method):
            calls["resolve"].append(method)
            return real_resolve(method)

        def _d3(mf, method, progress_stream=None):
            calls["d3"].append((getattr(mf, "xc", None), method))
            raise _ReachedD3()

        monkeypatch.setattr(sc, "resolve_xc", _resolve)
        monkeypatch.setattr(sc, "maybe_apply_d3", _d3)
        return calls

    @staticmethod
    def _h2():
        from quantui.molecule import Molecule

        return Molecule(["H", "H"], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])

    def _assert_resolved(self, calls):
        assert "PBE-D3" in calls["resolve"]
        assert calls["d3"], "maybe_apply_d3 was never reached"
        assert calls["d3"][0] == (resolve_xc("PBE-D3"), "PBE-D3")

    @pytest.mark.skipif(not _PYSCF_AVAILABLE, reason="needs PySCF")
    def test_session_calc_uses_resolve_xc(self, spy):
        from quantui.session_calc import run_in_session

        with pytest.raises(_ReachedD3):
            run_in_session(self._h2(), "PBE-D3", "STO-3G", verbose=0)
        self._assert_resolved(spy)

    @pytest.mark.skipif(not _PYSCF_AVAILABLE, reason="needs PySCF")
    def test_freq_calc_uses_resolve_xc(self, spy):
        from quantui.freq_calc import run_freq_calc

        with pytest.raises(_ReachedD3):
            run_freq_calc(self._h2(), "PBE-D3", "STO-3G")
        self._assert_resolved(spy)

    @pytest.mark.skipif(not _PYSCF_AVAILABLE, reason="needs PySCF")
    def test_tddft_calc_uses_resolve_xc(self, spy):
        from quantui.tddft_calc import run_tddft_calc

        with pytest.raises(_ReachedD3):
            run_tddft_calc(self._h2(), "PBE-D3", "STO-3G", nstates=1)
        self._assert_resolved(spy)

    @pytest.mark.skipif(not _PYSCF_AVAILABLE, reason="needs PySCF")
    def test_optimizer_uses_resolve_xc(self, spy):
        pytest.importorskip("ase")
        from quantui.optimizer import optimize_geometry

        with pytest.raises(_ReachedD3):
            optimize_geometry(self._h2(), "PBE-D3", "STO-3G", steps=1)
        self._assert_resolved(spy)

    @pytest.mark.skipif(not _PYSCF_AVAILABLE, reason="needs PySCF")
    def test_nmr_calc_uses_resolve_xc(self, spy):
        from quantui.nmr_calc import run_nmr_calc

        with pytest.raises(_ReachedD3):
            run_nmr_calc(self._h2(), "PBE-D3", "STO-3G")
        self._assert_resolved(spy)

    def test_script_template_embeds_alias_resolution(self):
        # The script-export template generates a standalone .py file
        # — can't depend on quantui imports — so the alias table is
        # inlined.
        from quantui.config import PYSCF_SCRIPT_TEMPLATE

        # Doubled braces are this template's literal-brace escape.
        assert "'wB97X-D3(BJ)': 'wb97x-v'" in PYSCF_SCRIPT_TEMPLATE
        assert (
            "_D3_VERSION = {{'PBE-D3': 'd3zero', 'wB97X-D3(BJ)': 'd3bj'}}"
            in PYSCF_SCRIPT_TEMPLATE
        )
        assert "mf.nlc = False" in PYSCF_SCRIPT_TEMPLATE
        assert "hyb_gga_xc_wb97x_d" not in PYSCF_SCRIPT_TEMPLATE


# =====================================================================
# Sanity: aliases stay in sync with config.SUPPORTED_METHODS
# =====================================================================


class TestAliasTableConsistency:
    def test_every_d3_method_has_an_alias(self):
        # If a method is in _NEEDS_D3 it MUST also be in _XC_ALIAS
        # — otherwise resolve_xc passes the display name straight to
        # PySCF, which is exactly the bug.
        for method in _NEEDS_D3:
            assert method in _XC_ALIAS, (
                f"{method!r} is in _NEEDS_D3 but not in _XC_ALIAS — "
                "PySCF will receive the display name and likely error."
            )

    def test_all_aliased_methods_in_supported_list(self):
        # Sanity: every alias key is actually a method the UI exposes
        # — otherwise the alias is dead code that no calc path can hit.
        from quantui.config import SUPPORTED_METHODS

        for method in _XC_ALIAS:
            assert method in SUPPORTED_METHODS, (
                f"{method!r} is aliased in _XC_ALIAS but not in "
                f"config.SUPPORTED_METHODS — dead code or removed method."
            )
