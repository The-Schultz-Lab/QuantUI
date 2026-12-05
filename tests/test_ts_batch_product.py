"""Transition state from reactant + product as a batch job (M-TS TS.4).

The app's reactant + product search (IDPP path, highest interior image,
then the Sella search) now runs in the batch worker too:
``options["product"]`` (a molecule dict) and ``options["n_images"]``,
filled by ``quantui submit --product FILE.xyz``, ``quantui-batch submit
--product FILE.xyz`` and the Calculate tab's Product picker. The guess
builder and Sella are stubbed here; ``tests/test_ts_guess.py`` covers the
guess itself.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from quantui.backends.base import CalculationRequest
from quantui.backends.batch_input import BatchInputError, load_request
from quantui.backends.worker import (
    _TS_GUESS,
    _TS_PROGRESS,
    _ts_state_key,
    run_worker_request,
)
from quantui.backends.worker_payload import ts_result_payload
from quantui.molecule import Molecule
from quantui.ts_guess import TSGuessResult
from quantui.ts_search import TSResult

ATOMS = ["C", "N", "H"]
HCN = [[0.0, 0.0, 0.0], [0.0, 0.0, 1.153], [0.18, 0.0, -1.05]]
HNC = [[0.0, 0.0, 0.0], [0.0, 0.0, 1.169], [0.17, 0.0, 2.15]]
MIDDLE = [[0.0, 0.0, 0.0], [0.0, 0.0, 1.18], [1.05, 0.0, 0.55]]


def _xyz(path, coords, atoms=ATOMS):
    path.write_text(
        f"{len(atoms)}\n\n"
        + "".join(f"{a} {x} {y} {z}\n" for a, (x, y, z) in zip(atoms, coords))
    )
    return path


def _job(tmp_path, options):
    job = tmp_path / "staging" / "hcn_ts"
    attempt = job / "attempt-01_job101"
    attempt.mkdir(parents=True)
    request = CalculationRequest(
        request_id="hcn_ts",
        calc_type="transition_state",
        method="RHF",
        basis="STO-3G",
        charge=0,
        multiplicity=1,
        molecule={"atoms": ATOMS, "coords": HCN},
        options=dict(options),
    )
    (job / "request.json").write_text(json.dumps(request.to_dict()))
    return job, attempt, request


def _guess(reactant, product, method, basis, **kw):
    images = [
        reactant,
        Molecule(ATOMS, MIDDLE, validate_spin=False),
        product,
    ]
    return TSGuessResult(
        method=method,
        basis=basis,
        images=images,
        energies_hartree=[-92.0, -91.9, -92.01],
        guess_index=1,
        path_fraction=[0.0, 0.5, 1.0],
        alignment_rmsd_ang=0.4,
    )


def _search(starts):
    def _run(molecule, method, basis, **kw):
        starts.append([list(r) for r in molecule.coordinates])
        kw["on_step"](molecule, -91.95)
        return TSResult(
            formula="CHN",
            method=method,
            basis=basis,
            molecule=molecule,
            energy_hartree=-91.95,
            converged=True,
            search_converged=True,
            n_steps=0,
            trajectory=[molecule],
            energies_hartree=[-91.95],
        )

    return _run


def _no_freq_check(result, **kw):
    result.freq = SimpleNamespace(converged=True)
    return result


@patch("quantui.ts_guess.check_search_possible")
@patch("quantui.ts_search.apply_frequency_check", side_effect=_no_freq_check)
class TestWorker:
    def _run(self, job, attempt, starts, guess=_guess):
        captured = {}

        def _payload(calc_type, outcome, staging_dir, request):
            captured["guess"] = getattr(outcome, "guess", None)
            return {"converged": True}

        with (
            patch("quantui.ts_guess.build_ts_guess", side_effect=guess) as build,
            patch("quantui.ts_search.run_ts_search", side_effect=_search(starts)),
            patch("quantui.backends.worker._build_payload", side_effect=_payload),
        ):
            out = run_worker_request(job / "request.json", attempt_dir=attempt)
        assert out.status == "success", out.error
        return build, captured

    def test_search_starts_from_the_guess(self, _f, _c, tmp_path):
        product = {"atoms": ATOMS, "coords": HNC}
        job, attempt, request = _job(tmp_path, {"product": product, "n_images": 3})
        starts = []
        build, captured = self._run(job, attempt, starts)
        args, kwargs = build.call_args
        reactant, prod = args[0], args[1]
        assert [list(r) for r in reactant.coordinates] == HCN
        assert [list(r) for r in prod.coordinates] == HNC
        assert (prod.charge, prod.multiplicity) == (0, 1)
        assert kwargs["n_images"] == 3
        assert starts == [MIDDLE]
        assert captured["guess"]["guess_index"] == 1
        saved = json.loads((job / _TS_GUESS).read_text())
        assert saved["key"] == _ts_state_key(request) and saved["guess"] == MIDDLE

    def test_a_saved_guess_is_not_rebuilt(self, _f, _c, tmp_path):
        product = {"atoms": ATOMS, "coords": HNC}
        job, attempt, request = _job(tmp_path, {"product": product})
        (job / _TS_GUESS).write_text(
            json.dumps(
                {
                    "key": _ts_state_key(request),
                    "guess": MIDDLE,
                    "spectra": {"guess_index": 4},
                }
            )
        )
        starts = []
        build, captured = self._run(job, attempt, starts)
        build.assert_not_called()
        assert starts == [MIDDLE]
        assert captured["guess"] == {"guess_index": 4}
        assert (
            "built from reactant + product in an earlier attempt"
            in (attempt / "live.log").read_text()
        )

    def test_a_resumed_search_keeps_its_guess_block(self, _f, _c, tmp_path):
        product = {"atoms": ATOMS, "coords": HNC}
        job, attempt, request = _job(tmp_path, {"product": product})
        key = _ts_state_key(request)
        (job / _TS_GUESS).write_text(
            json.dumps({"key": key, "guess": MIDDLE, "spectra": {"guess_index": 2}})
        )
        step = [[0.0, 0.0, 0.0], [0.0, 0.0, 1.17], [0.9, 0.0, 0.7]]
        (job / _TS_PROGRESS).write_text(
            json.dumps({"key": key, "trajectory": [MIDDLE, step], "energies": [-1, -2]})
        )
        starts = []
        build, captured = self._run(job, attempt, starts)
        build.assert_not_called()
        assert starts == [step]  # the saved last step, not the guess
        assert captured["guess"] == {"guess_index": 2}

    def test_a_different_product_is_a_different_calculation(self, _f, _c, tmp_path):
        job, attempt, request = _job(
            tmp_path, {"product": {"atoms": ATOMS, "coords": HNC}}
        )
        other = CalculationRequest.from_dict(
            dict(
                request.to_dict(),
                options={"product": {"atoms": ATOMS, "coords": MIDDLE}},
            )
        )
        assert _ts_state_key(other) != _ts_state_key(request)
        # A plain search keeps the key it had before TS.4 (running jobs resume).
        plain = CalculationRequest.from_dict(dict(request.to_dict(), options={}))
        assert set(_ts_state_key(plain)) == {
            "atoms",
            "method",
            "basis",
            "charge",
            "multiplicity",
            "solvent",
        }

    def test_plain_search_builds_no_guess(self, _f, _c, tmp_path):
        job, attempt, _ = _job(tmp_path, {})
        starts = []
        build, captured = self._run(job, attempt, starts)
        build.assert_not_called()
        assert starts == [HCN] and captured["guess"] is None
        assert not (job / _TS_GUESS).exists()


def test_payload_carries_the_guess_block():
    mol = Molecule(ATOMS, MIDDLE, validate_spin=False)
    freq = SimpleNamespace(
        displacements=None,
        thermo=None,
        energy_hartree=-91.95,
        homo_lumo_gap_ev=None,
        converged=True,
        n_iterations=3,
        method="RHF",
        basis="STO-3G",
        formula="CHN",
        frequencies_cm1=[-1200.0, 900.0, 2000.0],
        ir_intensities=[],
        raman_activities=[],
        zpve_hartree=0.01,
    )
    result = TSResult(
        formula="CHN",
        method="RHF",
        basis="STO-3G",
        molecule=mol,
        energy_hartree=-91.95,
        converged=True,
        search_converged=True,
        n_steps=0,
        trajectory=[mol],
        energies_hartree=[-91.95],
    )
    result.freq = freq
    assert (
        "ts_guess" not in ts_result_payload(result, trajectory_file="t.json")["spectra"]
    )
    result.guess = _guess(
        Molecule(ATOMS, HCN, validate_spin=False),
        Molecule(ATOMS, HNC, validate_spin=False),
        "RHF",
        "STO-3G",
    )
    block = ts_result_payload(result, trajectory_file="t.json")["spectra"]["ts_guess"]
    assert block["guess_index"] == 1 and block["n_images"] == 1
    result.guess = {"guess_index": 5}  # the saved block of a resumed job
    block = ts_result_payload(result, trajectory_file="t.json")["spectra"]["ts_guess"]
    assert block == {"guess_index": 5}


class TestSubmitInput:
    def test_product_file_becomes_the_option(self, tmp_path):
        reactant = _xyz(tmp_path / "hcn.xyz", HCN)
        product = _xyz(tmp_path / "hnc.xyz", HNC)
        request, warnings = load_request(
            reactant,
            calc_type="transition_state",
            method="RHF",
            options={"n_images": 5},
            product=product,
        )
        assert warnings == []
        prod = request.options["product"]
        assert prod["atoms"] == ATOMS and prod["coords"] == HNC
        assert (prod["charge"], prod["multiplicity"]) == (0, 1)
        assert prod["label"] == "hnc"
        assert request.options["n_images"] == 5

    def test_json_request_with_a_product_is_checked(self, tmp_path):
        path = tmp_path / "req.json"
        request = CalculationRequest(
            request_id="r1",
            calc_type="transition_state",
            method="RHF",
            basis="STO-3G",
            charge=0,
            multiplicity=1,
            molecule={"atoms": ATOMS, "coords": HCN},
            options={"product": {"atoms": ["N", "C", "H"], "coords": HNC}},
        )
        path.write_text(json.dumps(request.to_dict()))
        with pytest.raises(BatchInputError, match="different order"):
            load_request(path)

    @pytest.mark.parametrize(
        "calc, options, atoms, match",
        [
            ("frequency", {}, ATOMS, "only applies to transition_state"),
            ("transition_state", {}, ["C", "N"], "Reactant has 3 atoms"),
            ("transition_state", {}, ["C", "N", "O"], "different atoms"),
            ("transition_state", {"n_images": 99}, ATOMS, "n_images=99"),
            ("transition_state", {"n_images": 2.5}, ATOMS, "n_images=2.5"),
        ],
    )
    def test_refused_before_queueing(self, tmp_path, calc, options, atoms, match):
        reactant = _xyz(tmp_path / "hcn.xyz", HCN)
        coords = HNC[: len(atoms)]
        product = _xyz(tmp_path / "p.xyz", coords, atoms)
        with pytest.raises(BatchInputError, match=match):
            load_request(
                reactant,
                calc_type=calc,
                method="RHF",
                options=options,
                product=product,
            )

    def test_n_images_without_a_product_is_refused(self, tmp_path):
        reactant = _xyz(tmp_path / "hcn.xyz", HCN)
        with pytest.raises(BatchInputError, match="needs a product"):
            load_request(
                reactant,
                calc_type="transition_state",
                method="RHF",
                options={"n_images": 5},
            )


class TestCalculateTab:
    def test_batch_request_carries_the_picked_product(self):
        from quantui.app import QuantUIApp
        from quantui.app_runflow import TS_PRODUCT_XYZ
        from quantui.backends.dispatch import build_calculation_request

        app = QuantUIApp()
        app._molecule = Molecule(ATOMS, HCN)
        app.calc_type_dd.value = "Transition State"
        assert "product" not in build_calculation_request(app).options
        app._ts_product_dd.value = TS_PRODUCT_XYZ
        app._ts_product_xyz.value = "\n".join(
            f"{a} {x} {y} {z}" for a, (x, y, z) in zip(ATOMS, HNC)
        )
        app._ts_n_images_si.value = 4
        options = build_calculation_request(app).options
        assert options["product"]["atoms"] == ATOMS
        assert options["product"]["coordinates"] == HNC
        assert options["n_images"] == 4

    def test_empty_product_box_stops_the_submit(self, monkeypatch):
        from quantui import app_slurm
        from quantui.app import QuantUIApp
        from quantui.app_runflow import TS_PRODUCT_XYZ

        monkeypatch.setattr(app_slurm, "is_slurm_available", lambda: True)
        monkeypatch.setattr(app_slurm, "slurm_submit_block_reason", lambda _a: None)
        app = QuantUIApp()
        app._molecule = Molecule(ATOMS, HCN)
        app.calc_type_dd.value = "Transition State"
        app._ts_product_dd.value = TS_PRODUCT_XYZ
        app_slurm.submit_slurm_run(app)
        assert "box is empty" in app.run_status.value
        assert not getattr(app, "_calc_running", False)


@pytest.mark.slow
def test_real_worker_job_hcn_to_hnc(tmp_path):
    """Real PySCF + Sella through the worker: guess, search, payload."""
    pytest.importorskip("sella")
    pytest.importorskip("pyscf")
    job, attempt, _ = _job(
        tmp_path, {"product": {"atoms": ATOMS, "coords": HNC}, "n_images": 5}
    )
    out = run_worker_request(job / "request.json", attempt_dir=attempt)
    assert out.status == "success", out.error
    payload = json.loads((attempt / "result.json").read_text())
    guess = payload["spectra"]["ts_guess"]
    assert guess["n_images"] == 5 and 0 < guess["guess_index"] < 6
    ts = payload["spectra"]["transition_state"]
    assert ts["search_converged"] and ts["n_imaginary"] == 1
    assert "highest image: TS guess" in (attempt / "live.log").read_text()
