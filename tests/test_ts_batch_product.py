"""Transition State batch jobs from a reactant + product (M-TS TS.4 follow-up).

The app's QST2-style guess (``quantui.ts_guess``) as a batch input:
``quantui submit`` / ``quantui-batch submit ... --product P.xyz
[--n-images N]`` and the app's SLURM route carry the product geometry in
``options["product"]``; the worker builds the guess before the search, saves
``spectra["ts_guess"]`` as the app does, and a resubmission reuses a finished
guess (and image single points) only for the same inputs.

HCN -> HNC (atoms C, N, H). Energies are mocked except in the one slow real
job, which also goes through History ingest.
"""

from __future__ import annotations

import io
import json
import math
import random
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from quantui.backends.base import CalculationRequest
from quantui.backends.batch_input import (
    BatchInputError,
    check_ts_product,
    load_request,
)
from quantui.backends.worker import (
    _TS_GUESS_DONE,
    _TS_GUESS_PROGRESS,
    _TS_PROGRESS,
    _TS_SEARCH_DONE,
    run_worker_request,
)
from quantui.molecule import Molecule
from quantui.ts_guess import DEFAULT_N_IMAGES, MAX_N_IMAGES, MIN_N_IMAGES
from quantui.ts_search import TSResult
from tests import test_batch_submit as _batch_submit
from tests.test_batch_submit import needs_posix

# The fake login node (mock Slurm commands, an installed launcher).
cluster = _batch_submit.cluster

ATOMS = ["C", "N", "H"]
HCN = [[0.0, 0.0, 0.0], [0.0, 0.0, 1.153], [0.18, 0.0, -1.05]]
HNC = [[0.0, 0.0, 0.0], [0.0, 0.0, 1.169], [0.17, 0.0, 2.15]]


def _xyz(coords, atoms=ATOMS, title="t"):
    body = "".join(f"{a} {x} {y} {z}\n" for a, (x, y, z) in zip(atoms, coords))
    return f"{len(atoms)}\n{title}\n{body}"


@pytest.fixture
def files(tmp_path):
    r = tmp_path / "hcn.xyz"
    r.write_text(_xyz(HCN))
    p = tmp_path / "hnc.xyz"
    p.write_text(_xyz(HNC))
    return r, p


def _request(product=None, *, calc="transition_state", n_images=None, **kw):
    options = {}
    if product is not None:
        options["product"] = product
    if n_images is not None:
        options["n_images"] = n_images
    return CalculationRequest(
        request_id="r1",
        calc_type=calc,
        method="RHF",
        basis="STO-3G",
        charge=kw.pop("charge", 0),
        multiplicity=1,
        molecule={"atoms": list(ATOMS), "coords": [list(r) for r in HCN]},
        options=options,
        **kw,
    )


def _rotated(coords, angle=0.9, shift=(3.0, -1.0, 2.0)):
    c, s = math.cos(angle), math.sin(angle)
    return [[c * x - s * y + shift[0], s * x + c * y + shift[1], z + shift[2]]
            for x, y, z in coords]  # fmt: skip


# ── Submit-time checks (quantui submit / batch_input) ───────────────────────


class TestSubmitChecks:
    def test_product_goes_into_the_request(self, files):
        r, p = files
        request, warnings = load_request(
            r, calc_type="transition_state", method="RHF", basis="STO-3G", product=p
        )
        assert warnings == []
        block = request.options["product"]
        assert block["atoms"] == ATOMS and block["coords"] == HNC
        assert block["label"] == "hnc"
        # The default is written down, so the job says what it will run.
        assert request.options["n_images"] == DEFAULT_N_IMAGES
        assert "charge" not in block  # the reactant's, at run time
        request, _ = load_request(
            r, calc_type="transition_state", product=p, n_images=3
        )
        assert request.options["n_images"] == 3

    def test_product_file_is_copied_not_referenced(self, files, tmp_path):
        r, p = files
        request, _ = load_request(r, calc_type="transition_state", product=p)
        text = json.dumps(request.to_dict())
        assert str(p) not in text and str(tmp_path) not in text

    @pytest.mark.parametrize("calc", ["geometry_opt", "irc", "frequency"])
    def test_refused_for_other_calc_types(self, files, calc):
        r, p = files
        with pytest.raises(BatchInputError, match="only with --calc transition_state"):
            load_request(r, calc_type=calc, product=p)
        with pytest.raises(BatchInputError, match="only with --calc transition_state"):
            load_request(r, calc_type=calc, n_images=3)

    def test_n_images_needs_a_product(self, files):
        with pytest.raises(BatchInputError, match="--n-images needs --product"):
            load_request(files[0], calc_type="transition_state", n_images=3)

    @pytest.mark.parametrize(
        "n", [MIN_N_IMAGES - 1, MAX_N_IMAGES + 1, 2.5, True, "x", [3]]
    )
    def test_n_images_bounds(self, n):
        with pytest.raises(BatchInputError, match="whole number from"):
            check_ts_product(_request({"atoms": ATOMS, "coords": HNC}, n_images=n))

    def test_n_images_whole_number_spellings(self):
        for n, want in ((4, 4), (4.0, 4), ("5", 5)):
            req = _request({"atoms": ATOMS, "coords": HNC}, n_images=n)
            check_ts_product(req)
            assert req.options["n_images"] == want

    @pytest.mark.parametrize(
        "atoms, coords, refusal",
        [
            (["C", "N"], HNC[:2], "Reactant has 3 atoms but the product has 2"),
            (["C", "O", "H"], HNC, "contain different atoms"),
            (["N", "C", "H"], HNC, "different order"),
        ],
    )
    def test_atoms_must_correspond(self, tmp_path, files, atoms, coords, refusal):
        bad = tmp_path / "bad.xyz"
        bad.write_text(_xyz(coords, atoms))
        with pytest.raises(BatchInputError, match=refusal):
            load_request(files[0], calc_type="transition_state", product=bad)

    def test_same_structure_is_refused(self, tmp_path, files):
        same = tmp_path / "same.xyz"
        same.write_text(_xyz(_rotated(HCN)))
        with pytest.raises(BatchInputError, match="same structure"):
            load_request(files[0], calc_type="transition_state", product=same)

    def test_unreadable_product(self, tmp_path, files):
        bad = tmp_path / "bad.xyz"
        bad.write_text("5\ncut off\nC 0 0 0\n")
        with pytest.raises(BatchInputError, match="--product bad.xyz"):
            load_request(files[0], calc_type="transition_state", product=bad)
        with pytest.raises(BatchInputError, match="could not read file"):
            load_request(
                files[0], calc_type="transition_state", product=tmp_path / "nope.xyz"
            )

    def test_charge_and_multiplicity_must_match(self):
        prod = {"atoms": ATOMS, "coords": HNC, "charge": 1}
        with pytest.raises(BatchInputError, match="charge"):
            check_ts_product(_request(prod))
        prod = {"atoms": ATOMS, "coords": HNC, "multiplicity": 3}
        with pytest.raises(BatchInputError, match="multiplicity"):
            check_ts_product(_request(prod))
        prod = {"atoms": ATOMS, "coords": HNC, "charge": 0, "multiplicity": 1}
        req = _request(prod)
        check_ts_product(req)
        assert req.options["product"]["charge"] == 0

    def test_json_request_with_product(self, tmp_path):
        req = _request({"atoms": ATOMS, "coords": HNC}, n_images=4)
        path = tmp_path / "req.json"
        path.write_text(json.dumps(req.to_dict()))
        loaded, warnings = load_request(path)
        assert warnings == []
        assert loaded.options["product"]["coords"] == HNC
        # A JSON product on another calc type is refused, not just ignored.
        with pytest.raises(BatchInputError, match="only with"):
            load_request(path, calc_type="geometry_opt")

    def test_bad_product_block(self):
        with pytest.raises(BatchInputError, match="must be"):
            check_ts_product(_request(["C", "N", "H"]))
        with pytest.raises(BatchInputError, match="product.coords"):
            check_ts_product(_request({"atoms": ATOMS, "coords": HNC[:2]}))
        with pytest.raises(BatchInputError, match="unknown element"):
            check_ts_product(_request({"atoms": ["C", "N", "Q"], "coords": HNC}))

    def test_from_job_leaves_the_same_structure_test_to_the_worker(self):
        # A --from reactant's coordinates are only known when the job runs.
        req = _request(
            {"atoms": ATOMS, "coords": HCN}, run_context={"geometry_from": "/x"}
        )
        check_ts_product(req)
        with pytest.raises(BatchInputError, match="same structure"):
            check_ts_product(_request({"atoms": ATOMS, "coords": HCN}))

    def test_quantui_submit_prepare_only(self, files, tmp_path, monkeypatch):
        from tests.test_batch_submit import _capture

        monkeypatch.setenv("QUANTUI_JOBS_DIR", str(tmp_path / "jobs"))
        monkeypatch.setenv("QUANTUI_STAGING_DIR", str(tmp_path / "staging"))
        r, p = files
        rc, out, err = _capture(
            ["submit", str(r), "--calc", "transition_state", "--method", "RHF",
             "--basis", "STO-3G", "--product", str(p), "--n-images", "3",
             "--prepare-only", "--no-apptainer"]
        )  # fmt: skip
        assert rc == 0, err
        job = Path(out.strip().splitlines()[-1]).parent
        req = json.loads((job / "request.json").read_text())
        assert req["options"]["product"]["coords"] == HNC
        assert req["options"]["n_images"] == 3
        rc, _out, err = _capture(
            ["submit", str(r), "--calc", "frequency", "--product", str(p),
             "--prepare-only", "--no-apptainer"]
        )  # fmt: skip
        assert rc == 1 and "only with --calc transition_state" in err

    def test_cli_help_matches_the_image_bounds(self):
        from quantui.cli import _build_parser

        sub = next(a for a in _build_parser()._actions if a.dest == "command").choices[
            "submit"
        ]
        (n_action,) = [a for a in sub._actions if a.dest == "n_images"]
        assert f"default {DEFAULT_N_IMAGES}, {MIN_N_IMAGES}-{MAX_N_IMAGES}" in (
            n_action.help
        )


# ── The login-node launcher's port ──────────────────────────────────────────


@pytest.fixture
def launcher(tmp_path, monkeypatch):
    from quantui.batch_launcher import render_launcher
    from tests.test_batch_submit import _import_launcher

    monkeypatch.setenv("QUANTUI_JOBS_DIR", str(tmp_path / "jobs"))
    monkeypatch.setenv("QUANTUI_STAGING_DIR", str(tmp_path / "staging"))
    image = tmp_path / "quantui.sif"
    image.write_text("fake image")
    path = tmp_path / "quantui_batch_rendered.py"
    path.write_text(render_launcher(str(image), sys.executable, "t"), encoding="utf-8")
    return _import_launcher(path)


def _launcher_args(launcher, argv):
    return launcher.submit_parser("t").parse_args(argv)


class TestLauncherPort:
    def test_rmsd_matches_kabsch(self, launcher):
        from quantui.ts_guess import align_to_reference

        rng = random.Random(7)
        for n in (1, 2, 3, 5, 12):
            for _ in range(5):
                ref = [[rng.uniform(-2, 2) for _ in range(3)] for _ in range(n)]
                mob = [[v + rng.gauss(0, 0.3) for v in row] for row in ref]
                mob = _rotated(mob, rng.uniform(0, 6.28), (1.0, 2.0, -3.0))
                if rng.random() < 0.3:  # a mirror image: never reflected
                    mob = [[x, y, -z] for x, y, z in mob]
                _m, want = align_to_reference(ref, mob)
                assert launcher.aligned_rmsd(ref, mob) == pytest.approx(want, abs=1e-7)
        assert launcher.aligned_rmsd(HCN, _rotated(HCN)) < 1e-6

    @pytest.mark.parametrize(
        "product, n_images, calc, extra",
        [
            ({"atoms": ATOMS, "coords": HNC}, None, "transition_state", {}),
            ({"atoms": ATOMS, "coords": HNC, "label": "p"}, 15, "transition_state", {}),
            ({"atoms": ATOMS, "coords": HNC}, 16, "transition_state", {}),
            ({"atoms": ATOMS, "coords": HNC}, "3", "transition_state", {}),
            ({"atoms": ATOMS, "coords": HNC}, True, "transition_state", {}),
            (None, 3, "transition_state", {}),
            ({"atoms": ATOMS, "coords": HNC}, None, "geometry_opt", {}),
            ({"atoms": ATOMS[:2], "coords": HNC[:2]}, None, "transition_state", {}),
            ({"atoms": ["C", "O", "H"], "coords": HNC}, None, "transition_state", {}),
            ({"atoms": ["N", "C", "H"], "coords": HNC}, None, "transition_state", {}),
            ({"atoms": ATOMS, "coords": HNC, "charge": 1}, None, "transition_state", {}),
            ({"atoms": ATOMS, "coords": HNC, "multiplicity": 3}, None,
             "transition_state", {}),
            ({"atoms": ATOMS, "coords": _rotated(HCN)}, None, "transition_state", {}),
            ({"atoms": ATOMS, "coords": HCN}, None, "transition_state",
             {"run_context": {"geometry_from": "/x"}}),
            ({"atoms": ATOMS, "coords": HNC[:2]}, None, "transition_state", {}),
            ({"atoms": ["C", "N", "Q"], "coords": HNC}, None, "transition_state", {}),
            (["C"], None, "transition_state", {}),
        ],
    )  # fmt: skip
    def test_check_matches_quantui(self, launcher, product, n_images, calc, extra):
        theirs = _request(product, calc=calc, n_images=n_images, **extra)
        ours = json.loads(json.dumps(theirs.to_dict()))
        try:
            check_ts_product(theirs)
        except BatchInputError as exc:
            with pytest.raises(launcher.InputError) as ours_exc:
                launcher.check_ts_product(ours)
            assert str(ours_exc.value) == str(exc)
            return
        launcher.check_ts_product(ours)
        assert ours == json.loads(json.dumps(theirs.to_dict()))

    def test_request_matches_quantui_submit(self, launcher, files):
        r, p = files
        argv = [str(r), "--calc", "transition_state", "--method", "B3LYP",
                "--basis", "def2-SVP", "--product", str(p), "--n-images", "4"]  # fmt: skip
        (job,), failed = launcher.requests_from_args(
            _launcher_args(launcher, argv), {}, {}
        )
        assert not failed
        _label, ours, warnings, _dep = job
        assert warnings == []
        theirs, _ = load_request(
            r, calc_type="transition_state", method="B3LYP", basis="def2-SVP",
            product=p, n_images=4,
        )  # fmt: skip
        theirs = theirs.to_dict()
        ours.pop("request_id"), theirs.pop("request_id")
        assert ours == theirs

    def test_refusals_are_reported_per_file(self, launcher, files, capsys):
        r, p = files
        argv = [str(r), "--calc", "frequency", "--product", str(p)]
        jobs, failed = launcher.requests_from_args(
            _launcher_args(launcher, argv), {}, {}
        )
        assert failed and jobs == []
        assert "only with --calc transition_state" in capsys.readouterr().err

    def test_site_constants_carry_the_bounds(self, launcher):
        from quantui.ts_guess import SAME_STRUCTURE_RMSD_ANG

        assert launcher.SITE["ts_n_images"] == {
            "default": DEFAULT_N_IMAGES, "min": MIN_N_IMAGES, "max": MAX_N_IMAGES,
        }  # fmt: skip
        assert launcher.SITE["ts_same_structure_rmsd_ang"] == SAME_STRUCTURE_RMSD_ANG
        out = io.StringIO()
        real = sys.stdout
        sys.stdout = out
        try:
            launcher.main(["help"])
        finally:
            sys.stdout = real
        assert "--product FILE" in out.getvalue()
        assert f"(default {DEFAULT_N_IMAGES}, {MIN_N_IMAGES}-{MAX_N_IMAGES})" in (
            out.getvalue()
        )

    def test_results_summary_matches_quantui(self, launcher, tmp_path):
        from quantui.backends.result_summary import summarize
        from tests.slurm_ingest_helpers import sample_payload

        payload = sample_payload("transition_state")
        payload["spectra"]["ts_guess"] = {
            "n_images": 5, "guess_index": 3, "barrier_estimate_kcal": 41.26,
        }  # fmt: skip
        job = tmp_path / "job"
        attempt = job / "attempt-01_job1"
        attempt.mkdir(parents=True)
        ours = launcher.summarize(payload, job, attempt)
        assert ours == summarize(payload, job, attempt)
        assert any(
            "image 3 of 5 on the reactant -> product path (barrier estimate 41.3"
            in line
            for line in ours
        )


@needs_posix
class TestLauncherEndToEnd:
    def test_submit_with_product(self, cluster):
        (cluster.home / "hcn.xyz").write_text(_xyz(HCN))
        (cluster.home / "hnc.xyz").write_text(_xyz(HNC))
        r = cluster.run(
            "submit", "hcn.xyz", "--calc", "transition_state", "--method", "RHF",
            "--basis", "STO-3G", "--product", "hnc.xyz", "--n-images", "5",
        )  # fmt: skip
        assert r.returncode == 0, r.stderr
        (job,) = [d for d in cluster.staging.iterdir() if "_ts_" in d.name]
        req = json.loads((job / "request.json").read_text())
        assert req["options"]["product"]["coords"] == HNC
        assert req["options"]["n_images"] == 5
        assert "hnc.xyz" not in json.dumps(req)  # only its label, "hnc"
        r = cluster.run(
            "submit", "hcn.xyz", "--calc", "transition_state", "--product", "hcn.xyz"
        )
        assert r.returncode != 0 and "same structure" in r.stderr


# ── The worker ──────────────────────────────────────────────────────────────


def _job(tmp_path, *, product=HNC, n_images=3, method="RHF", molecule=HCN, **opts):
    job = tmp_path / "staging" / "hcn_ts"
    attempt = job / "attempt-01_job101"
    attempt.mkdir(parents=True)
    options = dict(opts)
    if product is not None:
        options["product"] = {"atoms": list(ATOMS), "coords": product, "label": "hnc"}
        options["n_images"] = n_images
    request = CalculationRequest(
        request_id="hcn_ts",
        calc_type="transition_state",
        method=method,
        basis="STO-3G",
        charge=0,
        multiplicity=1,
        molecule={"atoms": list(ATOMS), "coords": molecule},
        options=options,
    )
    (job / "request.json").write_text(json.dumps(request.to_dict()))
    return job, attempt, request


def _next_attempt(job, n):
    attempt = job / f"attempt-{n:02d}_job10{n}"
    attempt.mkdir()
    return attempt


class _Energies:
    """A mock single point: a barrier halfway along the H shift."""

    def __init__(self):
        self.calls = []

    def factory(self, method, basis, solvent, scf_rescue):
        self.args = (method, basis, solvent, scf_rescue)
        return self

    def __call__(self, mol):
        z = mol.coordinates[2][2]
        self.calls.append([list(r) for r in mol.coordinates])
        return -92.0 + 0.08 * math.exp(-((z - 0.55) ** 2))


def _fake_search(molecule, method, basis, **kw):
    kw["on_step"](molecule, -91.95)
    moved = Molecule(
        list(molecule.atoms),
        [[x + 0.01, y, z] for x, y, z in molecule.coordinates],
        validate_spin=False,
    )
    kw["on_step"](moved, -91.94)
    return TSResult(
        formula="CHN", method=method, basis=basis, molecule=moved,
        energy_hartree=-91.94, converged=True, search_converged=True, n_steps=1,
        trajectory=[molecule, moved], energies_hartree=[-91.95, -91.94],
    )  # fmt: skip


def _no_freq_check(result, **kw):
    result.freq = SimpleNamespace(converged=True)
    return result


class _Run:
    """run_worker_request with the energies, search and frequency check mocked."""

    def __init__(self):
        self.energies = _Energies()
        self.searched = []
        self.outcomes = []

    def __call__(self, job, attempt):
        def _search(molecule, method, basis, **kw):
            self.searched.append([list(r) for r in molecule.coordinates])
            return _fake_search(molecule, method, basis, **kw)

        def _payload(calc_type, outcome, staging_dir, request):
            self.outcomes.append(outcome)
            return {"converged": True}

        with (
            patch("quantui.ts_guess._default_energy_fn", self.energies.factory),
            patch("quantui.ts_search.run_ts_search", side_effect=_search),
            patch("quantui.ts_search.apply_frequency_check", _no_freq_check),
            patch("quantui.backends.worker._build_payload", side_effect=_payload),
        ):
            return run_worker_request(job / "request.json", attempt_dir=attempt)


class TestWorker:
    def test_guess_then_search_from_it(self, tmp_path):
        pytest.importorskip("sella")
        job, attempt, _req = _job(tmp_path)
        run = _Run()
        out = run(job, attempt)
        assert out.status == "success", out.error
        assert len(run.energies.calls) == 3 + 2
        assert run.energies.args == ("RHF", "STO-3G", None, True)
        guess = run.outcomes[0].guess
        assert guess is not None and guess.n_images == 3
        assert 0 < guess.guess_index < 4
        # The search starts from the highest interior image.
        assert run.searched[0] == guess.guess.coordinates
        assert guess.images[0].coordinates == HCN  # reactant frame kept
        log = (attempt / "live.log").read_text()
        assert "Product structure (hnc): CHN, 3 atoms" in log
        assert "Transition-state guess from reactant + product" in log
        assert "← highest image: TS guess" in log
        done = json.loads((job / _TS_GUESS_DONE).read_text())
        assert done["guess_index"] == guess.guess_index
        assert not (job / _TS_GUESS_PROGRESS).exists()
        search = json.loads((job / _TS_SEARCH_DONE).read_text())
        assert search["key"]["start"] == guess.guess.coordinates

    def test_resubmission_reuses_the_finished_guess_and_search(self, tmp_path):
        pytest.importorskip("sella")
        job, attempt, _req = _job(tmp_path)
        first = _Run()
        first(job, attempt)
        again = _Run()
        out = again(job, _next_attempt(job, 2))
        assert out.status == "success", out.error
        assert again.energies.calls == [] and again.searched == []
        g1, g2 = first.outcomes[0].guess, again.outcomes[0].guess
        assert g2.to_spectra() == g1.to_spectra()
        assert "transition-state guess was built in an earlier attempt" in (
            (job / "attempt-02_job102" / "live.log").read_text()
        )

    def test_killed_guess_keeps_its_finished_single_points(self, tmp_path):
        pytest.importorskip("sella")
        job, attempt, _req = _job(tmp_path)
        first = _Run()
        first(job, attempt)
        done = json.loads((job / _TS_GUESS_DONE).read_text())
        # As if killed after three single points, before the guess finished.
        points = [
            {"coords": c, "energy": e}
            for c, e in list(zip(done["images"], done["energies"]))[:3]
        ]
        (job / _TS_GUESS_PROGRESS).write_text(
            json.dumps({"key": done["key"], "points": points})
        )
        (job / _TS_GUESS_DONE).unlink()
        (job / _TS_SEARCH_DONE).unlink()
        again = _Run()
        attempt2 = _next_attempt(job, 2)
        assert again(job, attempt2).status == "success"
        assert len(again.energies.calls) == 2
        assert (
            again.outcomes[0].guess.to_spectra() == first.outcomes[0].guess.to_spectra()
        )
        assert (
            "3 image single point(s) already done"
            in (attempt2 / "live.log").read_text()
        )

    def test_state_from_other_inputs_is_never_reused(self, tmp_path):
        pytest.importorskip("sella")
        job, attempt, request = _job(tmp_path)
        _Run()(job, attempt)
        # The same job folder, now with another product: nothing carries over.
        other = [[0.0, 0.0, 0.0], [0.0, 0.0, 1.17], [0.3, 0.0, 2.1]]
        request.options["product"]["coords"] = other
        (job / "request.json").write_text(json.dumps(request.to_dict()))
        again = _Run()
        assert again(job, _next_attempt(job, 2)).status == "success"
        assert len(again.energies.calls) == 5 and len(again.searched) == 1
        assert again.outcomes[0].guess.images[-1].coordinates != HNC

    def test_plain_search_unchanged(self, tmp_path):
        pytest.importorskip("sella")
        job, attempt, _req = _job(tmp_path, product=None)
        run = _Run()
        assert run(job, attempt).status == "success"
        assert run.energies.calls == [] and run.searched[0] == HCN
        assert run.outcomes[0].guess is None
        assert not (job / _TS_GUESS_DONE).exists()
        assert "start" not in json.loads((job / _TS_SEARCH_DONE).read_text())["key"]

    def test_missing_sella_fails_before_any_single_point(self, tmp_path, monkeypatch):
        monkeypatch.setitem(sys.modules, "sella", None)
        job, attempt, _req = _job(tmp_path)
        run = _Run()
        out = run(job, attempt)
        assert out.status == "error" and "quantui[ts]" in out.error["user_message"]
        assert run.energies.calls == []

    def test_bad_product_at_run_time(self, tmp_path):
        pytest.importorskip("sella")
        # E.g. a --from reactant that turned out to be the product itself.
        job, attempt, _req = _job(tmp_path, product=HCN)
        run = _Run()
        out = run(job, attempt)
        assert out.status == "error" and "same structure" in out.error["user_message"]
        assert run.energies.calls == [] and run.searched == []
        assert not (job / _TS_PROGRESS).exists()


class TestPayload:
    def test_ts_guess_block_saved_like_the_app(self, monkeypatch):
        from quantui.backends import worker_payload
        from quantui.ts_guess import build_ts_guess

        monkeypatch.setattr(
            worker_payload, "freq_result_payload", lambda freq, mol: {"spectra": {}}
        )
        reactant = Molecule(ATOMS, HCN)
        guess = build_ts_guess(
            reactant, Molecule(ATOMS, HNC), n_images=3,
            progress_stream=io.StringIO(), energy_fn=_Energies(),
        )  # fmt: skip
        result = TSResult(
            formula="CHN", method="RHF", basis="STO-3G", molecule=reactant,
            energy_hartree=-92.0, converged=True, search_converged=True,
            n_steps=1, trajectory=[reactant], energies_hartree=[-92.0],
        )  # fmt: skip
        payload = worker_payload.ts_result_payload(result, trajectory_file="t.json")
        assert "ts_guess" not in payload["spectra"]
        result.guess = guess
        payload = worker_payload.ts_result_payload(result, trajectory_file="t.json")
        assert payload["spectra"]["ts_guess"] == guess.to_spectra()
        json.dumps(payload)  # result.json-safe


class TestIngest:
    def test_history_keeps_the_guess_profile(self, tmp_path, monkeypatch):
        from quantui import load_result
        from quantui.app_formatters import ts_guess_rows
        from quantui.backends.slurm_ingest import ingest_staging_success
        from tests.slurm_ingest_helpers import (
            make_staging_record,
            patch_results_root,
            sample_payload,
        )

        patch_results_root(tmp_path, monkeypatch)
        payload = sample_payload("transition_state")
        block = {
            "method": "idpp-highest-image", "interpolation": "idpp", "n_images": 3,
            "energies_hartree": [-92.0, -91.95, -91.9, None, -92.01],
            "path_fraction": [0.0, 0.2, 0.5, 0.8, 1.0], "guess_index": 2,
            "alignment_rmsd_ang": 0.4, "barrier_estimate_kcal": 62.75,
            "warnings": [],
        }  # fmt: skip
        payload["spectra"]["ts_guess"] = block
        record, _staging = make_staging_record(
            tmp_path, payload, calc_type="transition_state"
        )
        saved = ingest_staging_success(record, "")
        data = load_result(saved)
        assert data["spectra"]["ts_guess"] == block
        assert "2 of 3" in ts_guess_rows(data["spectra"]["ts_guess"])


# ── The app's SLURM route ───────────────────────────────────────────────────


def _ts_app(**overrides):
    from quantui.app_runflow import TS_PRODUCT_XYZ

    mol = Molecule(ATOMS, HCN)
    app = SimpleNamespace(
        _molecule=mol,
        method_dd=SimpleNamespace(value="RHF"),
        basis_dd=SimpleNamespace(value="STO-3G"),
        mult_si=SimpleNamespace(value=1),
        calc_type_dd=SimpleNamespace(value="Transition State"),
        solvent_dd=SimpleNamespace(value=""),
        solvent_cb=SimpleNamespace(value=False),
        _ts_fmax_fi=SimpleNamespace(value=0.01),
        max_steps_si=SimpleNamespace(value=100),
        _ts_product_dd=SimpleNamespace(value=TS_PRODUCT_XYZ),
        _ts_product_xyz=SimpleNamespace(value=_xyz(HNC)),
        _ts_n_images_si=SimpleNamespace(value=4),
    )
    for k, v in overrides.items():
        setattr(app, k, v)
    return app


class TestAppSlurmRoute:
    def test_pasted_product_is_passed_through(self):
        from quantui.backends.dispatch import build_calculation_request

        req = build_calculation_request(_ts_app(), request_id="ts1")
        assert req.calc_type == "transition_state"
        assert req.options["product"] == {
            "atoms": ATOMS,
            "coords": HNC,
            "label": "pasted XYZ",
        }
        assert req.options["n_images"] == 4
        assert req.options["fmax"] == 0.01

    def test_no_product_selected(self):
        from quantui.backends.dispatch import build_calculation_request

        app = _ts_app(_ts_product_dd=SimpleNamespace(value=""))
        req = build_calculation_request(app, request_id="ts2")
        assert "product" not in req.options and "n_images" not in req.options

    def test_saved_geometry_opt_product(self, tmp_path, monkeypatch):
        from quantui import save_result
        from quantui.backends.dispatch import build_calculation_request
        from quantui.results_storage import save_trajectory

        monkeypatch.setenv("QUANTUI_RESULTS_DIR", str(tmp_path))
        prod = Molecule(ATOMS, HNC)
        res = SimpleNamespace(
            formula="CHN", method="RHF", basis="STO-3G", energy_hartree=-91.6,
            homo_lumo_gap_ev=None, converged=True, n_iterations=1,
        )  # fmt: skip
        saved = save_result(res, calc_type="geometry_opt", molecule=prod)
        save_trajectory(saved, [prod], [-91.6])
        app = _ts_app(_ts_product_dd=SimpleNamespace(value=str(saved)))
        req = build_calculation_request(app, request_id="ts3")
        block = req.options["product"]
        assert block["coords"] == HNC and block["label"] == saved.name
        assert (block["charge"], block["multiplicity"]) == (0, 1)

    def test_bad_product_is_refused_before_submit(self, tmp_path):
        from quantui.app_slurm import submit_slurm_run
        from quantui.backends.registry import JobRegistry

        dispatched = []
        app = _ts_app(
            _ts_product_xyz=SimpleNamespace(value=_xyz(HCN, ["N", "C", "H"])),
            _job_registry=JobRegistry(
                jobs_root=tmp_path / "jobs", staging_root=tmp_path / "staging"
            ),
            _user_settings=SimpleNamespace(
                compute=SimpleNamespace(execution_backend="slurm")
            ),
            run_status=SimpleNamespace(value=""),
            run_output=SimpleNamespace(
                append_stdout=lambda *_a, **_k: None,
                append_display_data=lambda *_a, **_k: None,
            ),
            _calc_running=False,
            run_btn=SimpleNamespace(disabled=False),
            cancel_btn=SimpleNamespace(disabled=True),
            log_clear_btn=SimpleNamespace(disabled=False),
        )
        backend = SimpleNamespace(dispatch=lambda req, **kw: dispatched.append(req))
        with (
            patch("quantui.app_slurm.is_slurm_available", return_value=True),
            patch("quantui.app_slurm.slurm_backend_for_app", return_value=backend),
        ):
            submit_slurm_run(app)
        assert dispatched == []
        assert "Not submitted" in app.run_status.value
        assert "different order" in app.run_status.value
        assert app._calc_running is False and app.run_btn.disabled is False


# ── One real job (slow) ─────────────────────────────────────────────────────


@pytest.mark.slow
def test_real_job_hcn_to_hnc(tmp_path, monkeypatch):
    pytest.importorskip("sella")
    pytest.importorskip("pyscf")
    from quantui import load_result
    from quantui.backends.registry import JobRegistry
    from quantui.backends.result_summary import summarize
    from quantui.backends.slurm_ingest import ingest_staging_success

    job, attempt, request = _job(tmp_path, n_images=3)
    out = run_worker_request(job / "request.json", attempt_dir=attempt)
    assert out.status == "success", out.error
    payload = json.loads((attempt / "result.json").read_text())
    block = payload["spectra"]["ts_guess"]
    assert block["n_images"] == 3 and 0 < block["guess_index"] < 4
    assert len(block["energies_hartree"]) == 5
    assert all(e is not None for e in block["energies_hartree"])
    assert block["barrier_estimate_kcal"] > 0
    ts = payload["spectra"]["transition_state"]
    assert ts["n_imaginary"] == 1 and ts["verdict"].startswith("Transition state")
    assert "starting guess:   image" in "\n".join(summarize(payload, job, attempt))

    monkeypatch.setenv("QUANTUI_RESULTS_DIR", str(tmp_path / "results"))
    registry = JobRegistry(
        jobs_root=tmp_path / "jobs", staging_root=tmp_path / "staging"
    )
    record = registry.create(request, "cluster_slurm", status="success")
    saved = ingest_staging_success(record, "", attempt_dir=attempt)
    data = load_result(saved)
    assert data["spectra"]["ts_guess"] == block


class TestLauncherAsciiTerminal:
    """The login-node launcher may run under a C locale (ASCII stdio)."""

    def test_unencodable_text_is_folded_on_stdout_and_stderr(self, launcher):
        import io

        for errors in ("strict", "backslashreplace"):
            raw = io.BytesIO()
            stream = io.TextIOWrapper(raw, encoding="ascii", errors=errors)
            safe = launcher._EncodeSafeStream(stream)
            safe.write("RMSD 0.001 Å after superposition … ν 1248 cm⁻¹\n")
            stream.flush()
            assert raw.getvalue() == (
                b"RMSD 0.001 A after superposition ... ? 1248 cm-1\n"
            )

    def test_utf8_stream_is_untouched(self, launcher):
        import io

        raw = io.BytesIO()
        stream = io.TextIOWrapper(raw, encoding="utf-8")
        launcher._EncodeSafeStream(stream).write("1.000 Å …")
        stream.flush()
        assert raw.getvalue().decode("utf-8") == "1.000 Å …"

    def test_install_is_idempotent(self, launcher, monkeypatch):
        import sys as _sys

        monkeypatch.setattr(_sys, "stdout", _sys.stdout)
        monkeypatch.setattr(_sys, "stderr", _sys.stderr)
        launcher.make_output_encode_safe()
        launcher.make_output_encode_safe()
        assert isinstance(_sys.stdout, launcher._EncodeSafeStream)
        assert not isinstance(_sys.stdout._stream, launcher._EncodeSafeStream)
