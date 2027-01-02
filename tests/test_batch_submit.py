"""
Terminal batch submission: ``.xyz`` input, ``quantui submit --prepare-only``,
``quantui install-launcher``, and the host-side ``quantui-batch`` launcher.

The launcher runs on the login node with only the standard library, so it
re-implements QuantUI's prepare step; ``TestLauncherMatchesQuantUI`` holds that
port equal to QuantUI's own output. The end-to-end tests run the installed
script against fake ``sbatch``/``squeue``/``sacct``/``scancel`` on ``PATH``
(and a fake ``apptainer`` it must never call). Nothing here touches a real
cluster; on-cluster behaviour still needs the NCShare check list.
"""

import io
import json
import os
import shlex
import shutil
import stat
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from quantui import cli
from quantui.backends.base import CalculationRequest
from quantui.backends.batch_input import (
    BatchInputError,
    check_method,
    check_options,
    load_request,
    parse_option_pairs,
    request_from_xyz,
)
from quantui.backends.registry import JobRegistry

WATER_XYZ = """3
water
O   0.0000   0.0000   0.1173
H   0.0000   0.7572  -0.4692
H   0.0000  -0.7572  -0.4692
"""

needs_posix = pytest.mark.skipif(
    sys.platform == "win32" or shutil.which("bash") is None,
    reason="the launcher and its fake Slurm commands are POSIX scripts",
)


def _capture(argv):
    out, err = io.StringIO(), io.StringIO()
    real_out, real_err = sys.stdout, sys.stderr
    sys.stdout, sys.stderr = out, err
    try:
        rc = cli.main(argv)
    finally:
        sys.stdout, sys.stderr = real_out, real_err
    return rc, out.getvalue(), err.getvalue()


@pytest.fixture
def water(tmp_path):
    path = tmp_path / "water.xyz"
    path.write_text(WATER_XYZ)
    return path


@pytest.fixture
def roots(tmp_path, monkeypatch):
    monkeypatch.setenv("QUANTUI_JOBS_DIR", str(tmp_path / "jobs"))
    monkeypatch.setenv("QUANTUI_STAGING_DIR", str(tmp_path / "staging"))
    monkeypatch.delenv("QUANTUI_ENABLE_SLURM", raising=False)
    return tmp_path


# ---------------------------------------------------------------------------
# Building requests from files
# ---------------------------------------------------------------------------


class TestRequestFromXyz:
    def test_builds_request_with_molecule_and_settings(self, water):
        req, warnings = request_from_xyz(
            water,
            calc_type="frequency",
            method="B3LYP",
            basis="def2-SVP",
            preopt=True,
            options={"nstates": 5},
        )
        assert warnings == []
        assert req.calc_type == "frequency"
        assert (req.method, req.basis) == ("B3LYP", "def2-SVP")
        assert req.molecule["atoms"] == ["O", "H", "H"]
        assert req.molecule["coords"][1] == pytest.approx([0.0, 0.7572, -0.4692])
        assert (req.molecule["charge"], req.molecule["multiplicity"]) == (0, 1)
        assert req.options == {"nstates": 5, "preopt_before_run": True}
        assert req.request_id.startswith("water-")
        assert req.run_context == {"source_file": "water.xyz"}

    def test_request_ids_are_unique_per_call(self, water):
        a, _ = request_from_xyz(
            water, calc_type="single_point", method="RHF", basis="STO-3G"
        )
        b, _ = request_from_xyz(
            water, calc_type="single_point", method="RHF", basis="STO-3G"
        )
        assert a.request_id != b.request_id

    def test_atom_count_mismatch_is_an_error(self, tmp_path):
        # B2.11: a cut-off file must not run unattended.
        path = tmp_path / "cut.xyz"
        path.write_text("3\nwater, cut off\nO 0 0 0\nH 0 0 0.96\n")
        # The shared XYZ parser now rejects the mismatch itself (audit DATA-8).
        with pytest.raises(BatchInputError, match="header says 3 atoms"):
            request_from_xyz(
                path, calc_type="single_point", method="RHF", basis="STO-3G"
            )

    def test_requires_calc_type(self, water):
        with pytest.raises(BatchInputError, match="needs --calc"):
            request_from_xyz(water, calc_type=None, method="RHF", basis="STO-3G")

    def test_rejects_unknown_calc_type(self, water):
        with pytest.raises(BatchInputError, match="unknown --calc"):
            request_from_xyz(water, calc_type="md", method="RHF", basis="STO-3G")

    def test_rejects_impossible_spin(self, water):
        # Water has 10 electrons: a doublet is impossible.
        with pytest.raises(BatchInputError, match="do not fit"):
            request_from_xyz(
                water,
                calc_type="single_point",
                method="RHF",
                basis="STO-3G",
                multiplicity=2,
            )

    def test_rejects_unreadable_xyz(self, tmp_path):
        bad = tmp_path / "bad.xyz"
        bad.write_text("not a molecule\n")
        with pytest.raises(BatchInputError, match="could not read XYZ"):
            request_from_xyz(
                bad, calc_type="single_point", method="RHF", basis="STO-3G"
            )

    def test_warns_on_useless_preopt(self, water):
        _, warnings = request_from_xyz(
            water,
            calc_type="geometry_opt",
            method="B3LYP",
            basis="STO-3G",
            preopt=True,
        )
        assert any("--preopt has no effect" in w for w in warnings)

    def test_refuses_a_method_the_worker_cannot_run(self, water, tmp_path):
        # The worker fails any method outside SUPPORTED_METHODS, so it is
        # refused before it waits in the queue (it used to be a warning).
        with pytest.raises(BatchInputError, match="unknown method 'B3LPY'"):
            load_request(water, calc_type="single_point", method="B3LPY")
        with pytest.raises(BatchInputError, match="RHF for closed shells"):
            load_request(water, calc_type="single_point", method="HF")
        req, _ = request_from_xyz(
            water, calc_type="single_point", method="RHF", basis="STO-3G"
        )
        req.method = "hf"
        as_json = tmp_path / "req.json"
        as_json.write_text(json.dumps(req.to_dict()))
        with pytest.raises(BatchInputError, match="unknown method 'hf'"):
            load_request(as_json)

    def test_unknown_method_hints(self, water):
        with pytest.raises(BatchInputError, match="did you mean 'B3LYP'"):
            load_request(water, calc_type="single_point", method="B3LPY")
        # wB97X-D was replaced in 0.15.1 (DEC-038): say by what.
        with pytest.raises(BatchInputError, match=r"replaced by wB97X-D3\(BJ\)"):
            load_request(water, calc_type="single_point", method="wB97X-D")

    def test_force_flag_reaches_the_checks(self, water, monkeypatch):
        from quantui.backends import batch_input

        seen = {}
        real = batch_input.check_basis

        def spy(request, force=False):
            seen["force"] = force
            return real(request, force)

        monkeypatch.setattr(batch_input, "check_basis", spy)
        args = cli._build_parser().parse_args(
            [
                "submit",
                str(water),
                "--calc",
                "single_point",
                "--basis",
                "x-basis",
                "--force",
                "--dry-run",
            ]
        )
        assert args.force is True
        assert cli._cmd_submit(args) == 0
        assert seen["force"] is True

    def test_method_spelling_is_normalised(self, water):
        req, _ = load_request(water, calc_type="single_point", method=" wb97x-d3(bj) ")
        assert req.method == "wB97X-D3(BJ)"

    def test_single_point_and_nmr_take_preopt(self, water):
        # The worker pre-optimizes these too since ISSUE.19 #3.
        for calc_type in ("single_point", "nmr"):
            req, warnings = request_from_xyz(
                water, calc_type=calc_type, method="RHF", basis="STO-3G", preopt=True
            )
            assert req.options["preopt_before_run"] is True
            assert not any("--preopt" in w for w in warnings)

    def test_xyz_defaults_follow_the_app(self, water):
        from quantui import config

        req, _ = load_request(water, calc_type="single_point")
        assert (req.method, req.basis) == (config.DEFAULT_METHOD, config.DEFAULT_BASIS)
        assert (req.charge, req.multiplicity) == (0, 1)


class TestJsonOverrides:
    def _json(self, tmp_path):
        path = tmp_path / "req.json"
        path.write_text(
            json.dumps(
                {
                    "request_id": "keep-me",
                    "calc_type": "single_point",
                    "method": "RHF",
                    "basis": "STO-3G",
                    "charge": 0,
                    "multiplicity": 1,
                    "molecule": {
                        "atoms": ["H", "H"],
                        "coords": [[0, 0, 0], [0, 0, 0.74]],
                        "charge": 0,
                        "multiplicity": 1,
                    },
                }
            )
        )
        return path

    def test_unset_flags_keep_file_values(self, tmp_path):
        req, _ = load_request(self._json(tmp_path))
        assert (req.request_id, req.calc_type, req.method) == (
            "keep-me",
            "single_point",
            "RHF",
        )

    def test_flags_override_file_and_keep_molecule_in_step(self, tmp_path):
        req, _ = load_request(
            self._json(tmp_path),
            calc_type="frequency",
            basis="def2-SVP",
            charge=1,
            multiplicity=2,
            preopt=True,
        )
        assert (req.calc_type, req.basis) == ("frequency", "def2-SVP")
        assert (req.charge, req.molecule["charge"]) == (1, 1)
        assert (req.multiplicity, req.molecule["multiplicity"]) == (2, 2)
        assert req.options["preopt_before_run"] is True


class TestOptionPairs:
    def test_values_parse_as_json_when_possible(self):
        assert parse_option_pairs(
            ["nstates=10", "atom_indices=[0, 1]", "scan_type=bond", "x=true"]
        ) == {"nstates": 10, "atom_indices": [0, 1], "scan_type": "bond", "x": True}

    @pytest.mark.parametrize("bad", ["nstates", "=3"])
    def test_rejects_malformed_pairs(self, bad):
        with pytest.raises(BatchInputError):
            parse_option_pairs([bad])


# ---------------------------------------------------------------------------
# quantui submit
# ---------------------------------------------------------------------------


class TestSubmitPrepareOnly:
    def test_writes_job_dir_without_sbatch_or_site_gate(
        self, roots, water, monkeypatch
    ):
        monkeypatch.setattr(
            "quantui.backends.slurm.subprocess.run",
            lambda *a, **k: pytest.fail("sbatch must not run in --prepare-only"),
        )
        rc, out, err = _capture(
            [
                "submit",
                str(water),
                "--prepare-only",
                "--calc",
                "geometry_opt",
                "--method",
                "B3LYP",
                "--basis",
                "def2-SVP",
                "--job-name",
                "water opt",
                "--apptainer-image",
                "/images/q.sif",
            ]
        )
        assert rc == 0, err
        [script_line] = out.splitlines()
        script = Path(script_line)
        assert script.name == "submit.slurm" and script.is_file()
        job_dir = script.parent
        assert job_dir.name == "water_opt"
        assert job_dir.parent == roots / "staging"
        text = script.read_text()
        assert "/images/q.sif" in text
        assert "#SBATCH --job-name=water_opt" in text
        request = json.loads((job_dir / "request.json").read_text())
        assert request["calc_type"] == "geometry_opt"
        assert request["molecule"]["atoms"] == ["O", "H", "H"]
        assert "prepared water_opt" in err

        [record] = JobRegistry().list_all()
        assert record.status == "prepared"
        assert record.slurm_job_id is None
        assert record.job_dir == str(job_dir)

    def test_prepared_jobs_do_not_count_toward_concurrency(self, roots, water):
        for _ in range(3):  # above the default limit of 2
            rc, _out, err = _capture(
                ["submit", str(water), "--prepare-only", "--calc", "single_point"]
            )
            assert rc == 0, err
        assert JobRegistry().list_active() == []

    def test_bad_input_reports_and_continues(self, roots, water, tmp_path):
        rc, out, err = _capture(
            [
                "submit",
                str(tmp_path / "missing.xyz"),
                str(water),
                "--prepare-only",
                "--calc",
                "single_point",
            ]
        )
        assert rc == 1
        assert len(out.splitlines()) == 1  # the good one was still prepared
        assert "missing.xyz" in err

    def test_resource_overrides_are_validated(self, roots, water):
        rc, out, err = _capture(
            [
                "submit",
                str(water),
                "--prepare-only",
                "--calc",
                "single_point",
                "--memory-gb",
                "100000",
            ]
        )
        assert rc == 1
        assert out == ""
        assert "rejected" in err

    def test_job_name_with_several_inputs_gets_suffixes(self, roots, water):
        rc, out, err = _capture(
            [
                "submit",
                str(water),
                str(water),
                "--prepare-only",
                "--calc",
                "single_point",
                "--job-name",
                "x",
            ]
        )
        assert rc == 0, err
        assert [Path(line).parent.name for line in out.splitlines()] == ["x", "x_2"]

    def test_dry_run_and_prepare_only_conflict(self, roots, water):
        rc, _out, err = _capture(["submit", str(water), "--dry-run", "--prepare-only"])
        assert rc == 2
        assert "conflict" in err

    def test_xyz_dry_run_prints_estimate(self, roots, water):
        rc, out, err = _capture(
            ["submit", str(water), "--dry-run", "--calc", "frequency"]
        )
        assert rc == 0, err
        assert "frequency" in out and "cores=" in out and "not submitted" in out

    def test_bad_option_pair_is_a_usage_error(self, roots, water):
        rc, _out, err = _capture(
            ["submit", str(water), "--dry-run", "--calc", "tddft", "--option", "oops"]
        )
        assert rc == 2
        assert "KEY=VALUE" in err


# ---------------------------------------------------------------------------
# quantui install-launcher
# ---------------------------------------------------------------------------


def _launcher_text(**kw):
    from importlib import resources

    return (
        resources.files("quantui")
        .joinpath("data")
        .joinpath("launcher")
        .joinpath("quantui_batch.py")
        .read_text(encoding="utf-8")
    )


class TestInstallLauncher:
    def test_needs_an_image(self, tmp_path, monkeypatch):
        monkeypatch.delenv("APPTAINER_CONTAINER", raising=False)
        monkeypatch.delenv("SINGULARITY_CONTAINER", raising=False)
        rc, _out, err = _capture(["install-launcher", str(tmp_path / "bin")])
        assert rc == 1
        assert "inside the QuantUI image" in err

    def test_bakes_image_python_version_and_quantui_constants(
        self, roots, tmp_path, monkeypatch
    ):
        from quantui import __version__
        from quantui.batch_launcher import site_constants

        monkeypatch.setenv("APPTAINER_CONTAINER", "/opt/images/quantui.sif")
        rc, out, _err = _capture(["install-launcher", str(tmp_path / "bin")])
        assert rc == 0
        launcher = tmp_path / "bin" / "quantui-batch"
        text = launcher.read_text(encoding="utf-8")
        assert "@QUANTUI_" not in text
        assert os.access(launcher, os.X_OK) or sys.platform == "win32"
        assert "quantui-batch help" in out
        # Job folders are per user at run time, never the installer's.
        assert str(roots / "staging") not in text
        mod = _import_launcher(launcher)
        assert mod.DEFAULT_IMAGE == str(Path("/opt/images/quantui.sif"))
        assert mod.IMAGE_PYTHON == sys.executable
        assert mod.INSTALLED_FROM == __version__
        assert mod.SITE == json.loads(json.dumps(site_constants()))

    def test_values_with_backslashes_stay_valid_python(self, tmp_path):
        # A Windows path (C:\Users\...) pasted into a "..." literal is an
        # invalid \U escape; the rendered launcher must still import.
        from quantui.batch_launcher import render_launcher

        image = r"C:\Users\me\quantui.sif"
        python = r"C:\Program Files\Python\python.exe"
        path = tmp_path / "quantui_batch_rendered.py"
        path.write_text(render_launcher(image, python, 'v"1'), encoding="utf-8")
        mod = _import_launcher(path)
        assert mod.DEFAULT_IMAGE == image
        assert mod.IMAGE_PYTHON == python
        assert mod.INSTALLED_FROM == 'v"1'

    def test_refuses_to_overwrite_without_force(self, roots, tmp_path):
        dest = tmp_path / "bin"
        assert _capture(["install-launcher", str(dest), "--image", "/x.sif"])[0] == 0
        rc, _out, err = _capture(["install-launcher", str(dest), "--image", "/y.sif"])
        assert rc == 1 and "--force" in err
        assert (
            _capture(["install-launcher", str(dest), "--image", "/y.sif", "--force"])[0]
            == 0
        )
        assert _import_launcher(dest / "quantui-batch").DEFAULT_IMAGE == str(
            Path("/y.sif")
        )

    def test_launcher_template_is_python36_syntax(self):
        import ast

        # The launcher runs on the login node's own python3, not the image's.
        ast.parse(_launcher_text(), feature_version=(3, 6))

    def test_launcher_never_imports_quantui_or_starts_the_image(self):
        text = _launcher_text()
        assert "import quantui" not in text and "from quantui" not in text
        # "apptainer" appears only inside the generated worker command.
        calls = [ln for ln in text.splitlines() if '"apptainer"' in ln]
        assert calls == []


# ---------------------------------------------------------------------------
# The launcher's port of the prepare step == QuantUI's own
# ---------------------------------------------------------------------------


def _import_launcher(path):
    import importlib.machinery
    import importlib.util

    # The installed launcher has no .py suffix, so name the loader explicitly.
    loader = importlib.machinery.SourceFileLoader("quantui_batch_under_test", str(path))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def launcher(tmp_path, roots):
    """The rendered launcher, imported as a module (no subprocess)."""
    from quantui.batch_launcher import render_launcher

    image = tmp_path / "quantui.sif"
    image.write_text("fake image")
    path = tmp_path / "quantui_batch_rendered.py"
    path.write_text(
        render_launcher(str(image), sys.executable, "test"), encoding="utf-8"
    )
    mod = _import_launcher(path)
    mod.TEST_IMAGE = str(image)
    return mod


def _args(launcher, argv):
    return launcher.submit_parser("t").parse_args(argv)


_TM_XYZ = """7
MnO6 fragment
Mn  0.000  0.000  0.000
O   2.180  0.000  0.000
O  -2.180  0.000  0.000
O   0.000  2.180  0.000
O   0.000 -2.180  0.000
O   0.000  0.000  2.180
O   0.000  0.000 -2.180
"""


def _molecule(n_carbons):
    atoms = ["Mo", "O", "O"] + ["C"] * n_carbons + ["H"] * (2 * n_carbons)
    coords = [[float(i), 0.0, 0.0] for i in range(len(atoms))]
    return {"atoms": atoms, "coords": coords, "charge": 0, "multiplicity": 1}


class TestLauncherMatchesQuantUI:
    @pytest.mark.parametrize("freq_parallel", ["1", "0"])
    def test_resource_estimate(self, tmp_path, roots, monkeypatch, freq_parallel):
        from quantui.backends.base import CalculationRequest
        from quantui.backends.slurm_utils import estimate_slurm_resources
        from quantui.batch_launcher import render_launcher

        monkeypatch.setenv("QUANTUI_FREQ_PARALLEL", freq_parallel)
        path = tmp_path / f"l{freq_parallel}.py"
        path.write_text(
            render_launcher("/x.sif", sys.executable, "t"), encoding="utf-8"
        )
        mod = _import_launcher(path)
        assert mod.SITE["freq_parallel"] is (freq_parallel == "1")

        checked = 0
        for n_carbons in (0, 2, 5, 10):
            for calc in mod.SITE["calc_types"]:
                for method in ("RHF", "UHF", "B3LYP", "MP2"):
                    for basis in (
                        "STO-3G",
                        "def2-SVP",
                        "cc-pVTZ",
                        "6-31G*",
                        "6-31G(d,p)",
                        "lanl2dz",
                    ):
                        for mult in (1, 3):
                            mol = _molecule(n_carbons)
                            mol["multiplicity"] = mult
                            req = {
                                "request_id": "r",
                                "calc_type": calc,
                                "method": method,
                                "basis": basis,
                                "charge": 0,
                                "multiplicity": mult,
                                "molecule": mol,
                                # B2.4: walltime grows with these.
                                "options": {"nstates": 40, "steps": 25},
                            }
                            expected = estimate_slurm_resources(
                                CalculationRequest.from_dict(req)
                            )
                            assert mod.estimate(req) == expected, req
                            checked += 1
        assert checked == 4 * 9 * 4 * 6 * 2  # every combination compared

    def test_estimate_counts_transition_metal_electrons(self, launcher):
        # The old QuantUI table had no Mn/Mo, so these counted as 0 electrons.
        with_mo = launcher.estimate(
            {
                "calc_type": "single_point",
                "method": "RHF",
                "basis": "STO-3G",
                "molecule": {"atoms": ["Mo"] + ["H"] * 2, "charge": 0},
            }
        )
        with_h = launcher.estimate(
            {
                "calc_type": "single_point",
                "method": "RHF",
                "basis": "STO-3G",
                "molecule": {"atoms": ["H"] * 3, "charge": 0},
            }
        )
        assert with_mo["memory_gb"] > with_h["memory_gb"]

    @pytest.mark.parametrize(
        "text",
        [
            WATER_XYZ,
            "O 0 0 0\nH 0 0 1\nH 0 1 0\n",
            "3\n\nO 0 0 0\nH 0 0 1\nH 0 1 0\n",
            "3\n# title as comment\nO 0 0 0  # inline\nH 0 0 1 ! bang\nH 0 1 0\n",
            "# leading comment\n2\nH2\nH 0 0 0\nH 0 0 0.74\n",
            "5\nwrong count\nH 0 0 0\nH 0 0 0.74\n",
            _TM_XYZ,
            "2\nbad\nXx 0 0 0\nH 0 0 1\n",
            "2\nbad\nh 0 0 0\nH 0 0 1\n",
            "2\nbad\nH 0 0 zero\nH 0 0 1\n",
            "2\nbad\nH 0 0\nH 0 0 1\n",
            "",
            "# only a comment\n",
        ],
    )
    def test_xyz_parsing(self, launcher, text):
        from quantui.backends.batch_input import xyz_header_atom_count
        from quantui.molecule import parse_xyz_input

        try:
            expected = parse_xyz_input(text)
        except ValueError:
            with pytest.raises(launcher.InputError):
                launcher.parse_xyz(text)
            return
        declared = xyz_header_atom_count(text)
        if declared is not None and declared != len(expected[0]):
            # B2.11: batch input refuses what the app only warns about.
            with pytest.raises(launcher.InputError, match="first line says"):
                launcher.parse_xyz(text)
            return
        atoms, coords, _warnings = launcher.parse_xyz(text)
        assert (atoms, coords) == (list(expected[0]), [list(c) for c in expected[1]])

    def test_charge_multiplicity_check(self, launcher):
        from quantui.inorganic_guards import check_charge_multiplicity
        from quantui.xyz_input import electron_count

        # ["H"] at +1..+3 covers the no-electrons-left rule (audit DATA-8).
        for atoms in (
            ["O", "H", "H"],
            ["Mn"] + ["O"] * 6,
            ["N"],
            ["Fe", "Cl"],
            ["H"],
        ):
            for charge in (-1, 0, 1, 2, 3):
                for mult in range(0, 8):
                    ours = launcher.charge_mult_problem(atoms, charge, mult)
                    theirs = check_charge_multiplicity(
                        electron_count(atoms, charge), mult
                    )
                    assert (ours is None) == (theirs is None), (atoms, charge, mult)

    def test_xyz_request_matches_batch_input(self, launcher, water):
        argv = [
            str(water),
            "--calc",
            "frequency",
            "--method",
            "B3LYP",
            "--basis",
            "def2-SVP",
            "--preopt",
            "--solvent",
            "Water",
        ]
        ours, _ = launcher.build_request(water, _args(launcher, argv), {"nstates": 5})
        theirs, _ = request_from_xyz(
            water,
            calc_type="frequency",
            method="B3LYP",
            basis="def2-SVP",
            preopt=True,
            solvent="Water",
            options={"nstates": 5},
        )
        theirs = theirs.to_dict()
        assert ours["request_id"].split("-")[0] == theirs["request_id"].split("-")[0]
        ours.pop("request_id"), theirs.pop("request_id")
        assert ours == theirs

    @pytest.mark.parametrize(
        "method, refusal",
        [
            ("HF", "RHF for closed shells"),
            ("B3LPY", "unknown method 'B3LPY'"),
            ("B3LPY", "did you mean 'B3LYP'"),
            ("wB97X-D", r"replaced by wB97X-D3\(BJ\)"),
        ],
    )
    def test_refuses_a_method_the_worker_cannot_run(
        self, launcher, water, method, refusal
    ):
        # Same rule as batch_input.check_method: refused before sbatch.
        args = _args(launcher, [str(water), "--calc", "single_point"])
        req, warnings = launcher.build_request(water, args, {})
        assert warnings == []
        req["method"] = method
        with pytest.raises(launcher.InputError, match=refusal):
            launcher.check_method(req)
        theirs = CalculationRequest.from_dict(dict(req))
        with pytest.raises(BatchInputError, match=refusal):
            check_method(theirs)

    @pytest.mark.parametrize(
        "product_xyz, n_images, ok",
        [
            ("3\n\nO 0 0 0\nH 0 0.76 -0.47\nH 0 -0.76 -0.47\n", 5, True),
            ("3\n\nH 0 0.76 -0.47\nO 0 0 0\nH 0 -0.76 -0.47\n", None, False),
            ("2\n\nO 0 0 0\nH 0 0.76 -0.47\n", None, False),
            ("3\n\nO 0 0 0\nH 0 0.76 -0.47\nH 0 -0.76 -0.47\n", 40, False),
        ],
    )
    def test_product_matches_quantui(
        self, launcher, water, tmp_path, product_xyz, n_images, ok
    ):
        # Transition state from reactant + product (TS.4): same request,
        # same refusals as quantui submit --product.
        product = tmp_path / "product.xyz"
        product.write_text(product_xyz)
        extra = {} if n_images is None else {"n_images": n_images}
        argv = [str(water), "--calc", "transition_state", "--product", str(product)]
        args = _args(launcher, argv)
        ours, _ = launcher.build_request(water, args, dict(extra))
        if not ok:
            with pytest.raises(launcher.InputError):
                launcher.add_product(ours, args.product)
            with pytest.raises(BatchInputError):
                load_request(
                    water,
                    calc_type="transition_state",
                    options=dict(extra),
                    product=product,
                )
            return
        launcher.add_product(ours, args.product)
        theirs, _ = load_request(
            water, calc_type="transition_state", options=dict(extra), product=product
        )
        theirs = theirs.to_dict()
        ours.pop("request_id"), theirs.pop("request_id")
        assert ours == theirs
        assert ours["options"]["product"]["atoms"] == ["O", "H", "H"]

    def test_product_reaches_the_job_folder(self, roots, water, tmp_path):
        product = tmp_path / "product.xyz"
        product.write_text("3\n\nO 0 0 0\nH 0 0.80 -0.40\nH 0 -0.80 -0.40\n")
        rc, out, err = _capture(
            [
                "submit",
                str(water),
                "--prepare-only",
                "--calc",
                "transition_state",
                "--product",
                str(product),
            ]
        )
        assert rc == 0, err
        request = json.loads(
            (Path(out.splitlines()[0]).parent / "request.json").read_text()
        )
        assert request["options"]["product"]["coords"][1] == [0.0, 0.8, -0.4]

    @pytest.mark.parametrize("value", ["12", 2, 0, "auto", 1.5, "x", -3])
    def test_symmetry_number_option_matches_quantui(self, launcher, water, value):
        # Thermo sigma override (audit SCF-4): same normalisation/refusal.
        args = _args(launcher, [str(water), "--calc", "frequency"])
        req, _ = launcher.build_request(water, args, {"symmetry_number": value})
        theirs = CalculationRequest.from_dict(json.loads(json.dumps(req)))
        try:
            ours_warn = launcher.check_options(req)
        except launcher.InputError as exc:
            with pytest.raises(BatchInputError) as theirs_exc:
                check_options(theirs)
            assert str(exc) == str(theirs_exc.value)
            return
        assert ours_warn == check_options(theirs) == []
        assert req["options"] == theirs.options

    def test_method_spelling_is_normalised(self, launcher, water):
        args = _args(launcher, [str(water), "--calc", "geometry_opt"])
        req, _ = launcher.build_request(water, args, {})
        req["method"] = "cam-b3lyp"
        launcher.check_method(req)
        assert req["method"] == "CAM-B3LYP"

    @pytest.mark.parametrize(
        "basis", ["def2-SVP", "6-31G*", "6-31G(d,p)", "6-31+G**", "6-311++G(2df,2p)"]
    )
    def test_default_job_name(self, launcher, water, basis):
        from quantui.backends.base import CalculationRequest
        from quantui.backends.slurm_utils import default_job_name

        req, _ = launcher.build_request(
            water,
            _args(
                launcher,
                [
                    str(water),
                    "--calc",
                    "geometry_opt",
                    "--method",
                    "B3LYP",
                    "--basis",
                    basis,
                ],
            ),
            {},
        )
        assert launcher.default_job_name(req) == default_job_name(
            CalculationRequest.from_dict(req)
        )
        assert launcher.default_job_name(req).startswith("water_opt_B3LYP_")

    @pytest.mark.parametrize("email", [None, "me@example.edu"])
    @pytest.mark.parametrize("gpu", [False, True])
    def test_job_folder_script_and_record(
        self, launcher, roots, water, email, gpu, monkeypatch
    ):
        if gpu:
            monkeypatch.setenv("QUANTUI_SLURM_GRES", "gpu:h200:1")
            monkeypatch.setenv("QUANTUI_SLURM_QOS", "nccu_h200_hp")
            monkeypatch.setenv("QUANTUI_SLURM_ACCOUNT", "lab")
        monkeypatch.delenv("QUANTUI_SLURM_NV", raising=False)
        from quantui.backends.base import CalculationRequest
        from quantui.backends.registry import JobRecord
        from quantui.backends.slurm import SlurmBackend

        req, _ = launcher.build_request(
            water, _args(launcher, [str(water), "--calc", "frequency"]), {}
        )
        res = launcher.resolve_resources(req, _args(launcher, [str(water)]))
        ours = launcher.prepare_job(req, res, "jobA", email, launcher.TEST_IMAGE)
        # Read our record now, then drop it: QuantUI's prepare() below gets
        # the same request, and a taken id would be replaced by a fresh one.
        our_record = roots / "jobs" / (req["request_id"] + ".json")
        mine = json.loads(our_record.read_text())
        our_record.unlink()

        backend = SlurmBackend(
            registry=JobRegistry(), apptainer_image=launcher.TEST_IMAGE
        )
        record = backend.prepare(
            CalculationRequest.from_dict(req), job_name="jobB", email=email
        )
        theirs = Path(record.job_dir) / "submit.slurm"

        a, b = ours.parent, theirs.parent
        # The one intended difference: the launcher runs the image's Python by
        # the path recorded when it was installed from that image; the app
        # may run in another image, so it uses plain ``python`` (B2.1).
        mine_text = ours.read_text().replace(
            f" {shlex.quote(launcher.IMAGE_PYTHON)} -m quantui.", " python -m quantui."
        )
        assert mine_text.replace(str(a), "DIR").replace("jobA", "NAME") == (
            theirs.read_text().replace(str(b), "DIR").replace("jobB", "NAME")
        )
        assert ("--nv " in mine_text) is gpu
        assert ("#SBATCH --gres=gpu:h200:1" in mine_text) is gpu
        assert json.loads((a / "request.json").read_text()) == json.loads(
            (b / "request.json").read_text()
        )
        loaded = JobRecord.from_dict(mine)
        assert set(mine) == set(loaded.to_dict())
        assert (loaded.status, loaded.job_dir, loaded.resources) == (
            "prepared",
            str(a),
            res,
        )

    @pytest.mark.parametrize(
        "env",
        [
            {"QUANTUI_SLURM_GRES": "shard:1", "QUANTUI_SLURM_NV": "1"},
            {"QUANTUI_SLURM_GRES": "gpu:h200:1", "QUANTUI_SLURM_NV": "0"},
            {"QUANTUI_SLURM_GRES": "gpu:h200:1"},
            {"QUANTUI_SLURM_GRES": "tmpdisk:10"},
        ],
    )
    def test_gpu_decision_matches_quantui(self, launcher, monkeypatch, env):
        from quantui.backends import cluster_config as cfg

        for var in ("QUANTUI_SLURM_GRES", "QUANTUI_SLURM_NV"):
            monkeypatch.delenv(var, raising=False)
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        assert launcher.gpu_requested() == cfg.gpu_requested()

    @pytest.mark.parametrize(
        "calc",
        [
            "single_point",
            "geometry_opt",
            "transition_state",
            "irc",
            "frequency",
            "tddft",
            "nmr",
            "retry",
        ],
    )
    def test_results_summary_matches_quantui(self, launcher, tmp_path, calc):
        # B2.11: `quantui results` (in the image) and `quantui-batch results`
        # (login node) print the same summary.
        from quantui.backends.result_summary import summarize
        from tests.slurm_ingest_helpers import sample_payload

        payload = sample_payload("frequency" if calc == "retry" else calc)
        if calc == "retry":
            payload["spectra"]["ir"]["imaginary_mode_retry"] = {
                "followed_cm1": [-39.4],
                "reopt_steps": 7,
            }
        job = tmp_path / "job"
        attempt = job / "attempt-01_job1"
        attempt.mkdir(parents=True)
        (attempt / "result.json").write_text(json.dumps(payload))
        ours = launcher.summarize(payload, job, attempt)
        assert ours == summarize(payload, job, attempt)
        if calc == "retry":
            assert any("saddle-point retry" in line for line in ours)
        if calc == "transition_state":
            # The verdict's count (noise left out), never "not a true minimum".
            text = "\n".join(ours)
            assert "imaginary modes:  1 (1246.0i cm-1); a transition state" in text
            assert "verdict:          Transition state" in text and "cm-1" in text
            assert "not a true minimum" not in text

    def test_overrides_are_validated_like_quantui(self, launcher, water):
        args = _args(
            launcher,
            [
                str(water),
                "--calc",
                "single_point",
                "--memory-gb",
                "100000",
                "--walltime",
                "03:00:00",
            ],
        )
        req, _ = launcher.build_request(water, args, {})
        with pytest.raises(launcher.InputError, match="memory_gb=100000"):
            launcher.resolve_resources(req, args)

    def test_launcher_job_reaches_history(
        self, launcher, roots, water, tmp_path, monkeypatch
    ):
        from types import SimpleNamespace
        from unittest.mock import patch

        from quantui.app_slurm import ingest_finished_jobs_on_startup
        from tests.slurm_ingest_helpers import patch_results_root, sample_payload

        results = patch_results_root(tmp_path, monkeypatch)
        req, _ = launcher.build_request(
            water, _args(launcher, [str(water), "--calc", "single_point"]), {}
        )
        res = launcher.resolve_resources(req, _args(launcher, [str(water)]))
        script = launcher.prepare_job(req, res, None, None, launcher.TEST_IMAGE)
        attempt = script.parent / "attempt-01_job4242"
        attempt.mkdir()
        (attempt / "result.json").write_text(json.dumps(sample_payload("single_point")))
        app = SimpleNamespace(
            _job_registry=JobRegistry(), _slurm_active_request_id=None
        )
        with (
            patch("quantui.app_slurm.is_slurm_available", return_value=False),
            patch("quantui.app_runflow.refresh_results_browser"),
        ):
            assert len(ingest_finished_jobs_on_startup(app)) == 1
        assert len(list(results.iterdir())) == 1

    def test_job_root_follows_env_then_user_setting(
        self, launcher, tmp_path, monkeypatch
    ):
        settings = tmp_path / "settings.json"
        settings.write_text(json.dumps({"compute": {"slurm_job_root": "/scratch/me"}}))
        monkeypatch.setenv("QUANTUI_SETTINGS_PATH", str(settings))
        monkeypatch.delenv("QUANTUI_STAGING_DIR", raising=False)
        assert launcher.staging_root() == Path("/scratch/me")
        monkeypatch.setenv("QUANTUI_STAGING_DIR", str(tmp_path / "env"))
        assert launcher.staging_root() == tmp_path / "env"


# ---------------------------------------------------------------------------
# quantui-batch, end to end on a fake login node
# ---------------------------------------------------------------------------


def _write_exe(path: Path, body: str) -> None:
    path.write_text(body)
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


@pytest.fixture
def cluster(tmp_path):
    """Fake login node: mock Slurm commands on PATH, a launcher, a home dir.

    ``apptainer`` is also on PATH, as a trap: the launcher must never run it.
    """
    mock = tmp_path / "mock"
    bindir = mock / "bin"
    bindir.mkdir(parents=True)
    home = tmp_path / "home"
    home.mkdir()
    image = tmp_path / "quantui.sif"
    image.write_text("fake image")
    py = sys.executable

    _write_exe(
        bindir / "apptainer", f'#!/bin/bash\necho "$*" >> {mock}/apptainer.log\n'
    )
    _write_exe(
        bindir / "sbatch",
        f"""#!/bin/bash
n=$(( $(cat {mock}/next_id 2>/dev/null || echo 1000) + 1 ))
echo $n > {mock}/next_id
printf '%s\\n' "$*" >> {mock}/sbatch.log
env | grep -E '^(SLURM|SBATCH)_' >> {mock}/sbatch_env.log
echo "$n"
""",
    )
    _write_exe(bindir / "squeue", f"#!/bin/bash\ncat {mock}/queue 2>/dev/null\n")
    _write_exe(
        bindir / "sacct",
        f'#!/bin/bash\njid="$2"\ncat "{mock}/sacct_$jid" 2>/dev/null\n',
    )
    _write_exe(bindir / "scancel", f'#!/bin/bash\necho "$*" >> {mock}/scancel.log\n')

    env = dict(os.environ)
    env.update(
        HOME=str(home),
        PATH=f"{bindir}{os.pathsep}{env.get('PATH', '')}",
        QUANTUI_LOG_DIR=str(tmp_path / "logs"),
    )
    for var in (
        "QUANTUI_ENABLE_SLURM",
        "QUANTUI_BATCH_IMAGE",
        "QUANTUI_JOBS_DIR",
        "QUANTUI_STAGING_DIR",
        "QUANTUI_MAX_CONCURRENT_JOBS",
        "QUANTUI_SETTINGS_PATH",
    ):
        env.pop(var, None)

    install = subprocess.run(
        [
            py,
            "-m",
            "quantui.cli",
            "install-launcher",
            str(tmp_path / "shared-bin"),
            "--image",
            str(image),
        ],
        env=env,
        capture_output=True,
        text=True,
        cwd=str(home),
    )
    assert install.returncode == 0, install.stderr
    launcher_path = tmp_path / "shared-bin" / "quantui-batch"
    (home / "water.xyz").write_text(WATER_XYZ)

    class Cluster:
        staging = home / ".quantui" / "staging"
        jobs = home / ".quantui" / "jobs"

        def run(self, *args, extra_env=None, cwd=None):
            e = dict(env)
            e.update(extra_env or {})
            return subprocess.run(
                [py, str(launcher_path), *args],
                env=e,
                capture_output=True,
                text=True,
                cwd=str(cwd or home),
            )

        def submit_water(self, *extra, extra_env=None):
            return self.run(
                "submit",
                "water.xyz",
                "--calc",
                "single_point",
                "--method",
                "RHF",
                "--basis",
                "STO-3G",
                *extra,
                extra_env=extra_env,
            )

        def set_queue(self, *rows):
            """Rows are "id|STATE|script" or "id|STATE|reason|script"."""
            lines = []
            for row in rows:
                parts = row.split("|")
                if len(parts) == 3:
                    parts.insert(2, "None")
                lines.append("|".join(parts) + "\n")
            (mock / "queue").write_text("".join(lines))

        def set_sacct(self, job_id, text):
            (mock / f"sacct_{job_id}").write_text(textwrap.dedent(text).lstrip())

        def log(self, name):
            path = mock / name
            return path.read_text() if path.exists() else ""

    c = Cluster()
    c.image = image
    c.shared = tmp_path / "shared-bin"
    c.home = home
    c.mock = mock
    return c


@needs_posix
class TestLauncherEndToEnd:
    def test_submit_writes_job_and_sbatches_without_the_image(self, cluster):
        r = cluster.submit_water()
        assert r.returncode == 0, r.stderr
        name = "water_sp_RHF_STO-3G"
        assert f"submitted {name}  (Slurm job 1001;" in r.stdout
        job_dir = cluster.staging / name
        assert (job_dir / ".quantui-batch-jobs").read_text().startswith("1001\t")
        script = job_dir / "submit.slurm"
        assert cluster.log("sbatch.log").strip() == f"--parsable {script}"
        assert str(cluster.image) in script.read_text()
        [record] = list(cluster.jobs.glob("*.json"))
        assert json.loads(record.read_text())["job_dir"] == str(job_dir)
        assert cluster.log("apptainer.log") == ""  # never on the login node

    def test_sbatch_does_not_inherit_the_callers_job_variables(self, cluster):
        r = cluster.submit_water(
            extra_env={
                "SLURM_CPUS_PER_TASK": "2",
                "SLURM_JOB_ID": "77",
                "SBATCH_X": "1",
            }
        )
        assert r.returncode == 0, r.stderr
        # SBATCH_* are the user's own sbatch defaults and pass through.
        assert cluster.log("sbatch_env.log") == "SBATCH_X=1\n"

    def test_estimate_submits_nothing(self, cluster):
        r = cluster.run("estimate", "water.xyz", "--calc", "frequency")
        assert r.returncode == 0, r.stderr
        assert "cores" in r.stdout and "nothing submitted" in r.stdout
        assert cluster.log("sbatch.log") == ""
        assert not cluster.staging.exists()

    def test_status_follows_a_job_from_queue_to_done(self, cluster):
        assert cluster.submit_water("--job-name", "h2o").returncode == 0
        script = cluster.staging / "h2o" / "submit.slurm"

        cluster.set_queue(f"1001|PENDING|{script}")
        r = cluster.run("status")
        assert "h2o" in r.stdout and "PENDING" in r.stdout
        assert "1 of 2 allowed" in r.stdout

        attempt = cluster.staging / "h2o" / "attempt-01_job1001"
        attempt.mkdir()
        (attempt / "progress.json").write_text(
            json.dumps({"stage": "running", "message": "SCF", "percent": 40.0})
        )
        cluster.set_queue(f"1001|RUNNING|{script}")
        r = cluster.run("status")
        assert "RUNNING" in r.stdout and "40%  SCF" in r.stdout

        (attempt / "result.json").write_text(json.dumps({"converged": True}))
        cluster.set_queue()
        cluster.set_sacct("1001", "1001|COMPLETED|00:01:00|\n")
        r = cluster.run("status")
        assert "DONE" in r.stdout and "quantui-batch results h2o" in r.stdout

    def test_out_of_memory_gets_a_rerun_hint(self, cluster):
        assert cluster.submit_water("--job-name", "big").returncode == 0
        (cluster.staging / "big" / "attempt-01_job1001").mkdir()
        cluster.set_sacct(
            "1001",
            """
            1001|OUT_OF_MEMORY|00:10:00|
            1001.batch|OUT_OF_MEMORY|00:10:00|31.5G
            """,
        )
        r = cluster.run("status")
        assert "OUT_OF_MEMORY" in r.stdout
        assert "used 31.5G" in r.stdout
        assert "quantui-batch rerun big --more-memory" in r.stdout

    def test_rerun_passes_sbatch_overrides_and_records_new_id(self, cluster):
        assert cluster.submit_water("--job-name", "big").returncode == 0
        r = cluster.run("rerun", "big", "--mem=64G")
        assert r.returncode == 0, r.stderr
        assert "Slurm job 1002" in r.stdout
        script = cluster.staging / "big" / "submit.slurm"
        assert cluster.log("sbatch.log").splitlines()[-1] == (
            f"--parsable --mem=64G {script}"
        )
        ids = (cluster.staging / "big" / ".quantui-batch-jobs").read_text().split()
        assert ids[0] == "1001" and "1002" in ids

    def test_rerun_refuses_a_job_that_is_still_running(self, cluster):
        assert cluster.submit_water("--job-name", "busy").returncode == 0
        cluster.set_queue(f"1001|RUNNING|{cluster.staging / 'busy' / 'submit.slurm'}")
        r = cluster.run("rerun", "busy")
        assert r.returncode == 1
        assert "still running" in r.stderr

    def test_concurrent_job_limit_counts_only_quantui_jobs(self, cluster):
        s = cluster.staging
        s.mkdir(parents=True, exist_ok=True)
        cluster.set_queue(
            f"900|RUNNING|{s / 'a' / 'submit.slurm'}",
            f"901|PENDING|{s / 'b' / 'submit.slurm'}",
            "902|RUNNING|/home/me/other-project/job.sbatch",
        )
        r = cluster.submit_water()
        assert r.returncode == 1
        assert "limit 2" in r.stderr
        assert cluster.log("sbatch.log") == ""

        r = cluster.submit_water(extra_env={"QUANTUI_MAX_CONCURRENT_JOBS": "5"})
        assert r.returncode == 0, r.stderr

    def test_bad_spin_never_reaches_sbatch(self, cluster):
        r = cluster.submit_water("--mult", "2")
        assert r.returncode == 1
        assert "do not fit" in r.stderr
        assert cluster.log("sbatch.log") == ""
        assert not cluster.staging.exists()

    def test_log_cancel_and_path(self, cluster):
        assert cluster.submit_water("--job-name", "h2o").returncode == 0
        job_dir = cluster.staging / "h2o"
        assert cluster.run("log", "h2o").stdout.startswith("h2o has not started")
        attempt = job_dir / "attempt-01_job1001"
        attempt.mkdir()
        (attempt / "live.log").write_text("SCF converged\n")
        assert "SCF converged" in cluster.run("log", "h2o").stdout

        cluster.set_queue(f"1001|RUNNING|{job_dir / 'submit.slurm'}")
        assert cluster.run("cancel", "h2o").returncode == 0
        assert cluster.log("scancel.log").strip() == "1001"
        assert cluster.run("path", "h2").stdout.strip() == str(job_dir)

    def test_unknown_job_and_help(self, cluster):
        r = cluster.run("log", "nope")
        assert r.returncode == 1 and "no job folder" in r.stderr
        r = cluster.run("help")
        assert r.returncode == 0
        assert str(cluster.image) in r.stdout
        assert str(cluster.staging) in r.stdout  # this user's, not the installer's


# ---------------------------------------------------------------------------
# quantui-batch workflow features: presets, --from, --queue-rest, duplicate
# guard, rerun --more-*, results, check, job tag, solvent checks
# ---------------------------------------------------------------------------


def _request_of(job_dir):
    return json.loads((job_dir / "request.json").read_text())


def _freq_result(imaginary=(-48.3,), strong=((1019.0, 113.0), (996.0, 217.0))):
    freqs = list(imaginary) + [400.0 + i for i in range(10)] + [f for f, _ in strong]
    ints = [0.1] * len(imaginary) + [1.0] * 10 + [i for _, i in strong]
    return {
        "calc_type": "frequency",
        "method": "B3LYP",
        "basis": "def2-SVP",
        "formula": "H2O",
        "converged": True,
        "energy_hartree": -76.4,
        "homo_lumo_gap_ev": 7.1,
        "spectra": {
            "ir": {
                "frequencies_cm1": freqs,
                "ir_intensities": ints,
                "thermo": {"G_hartree": -76.39, "temperature_k": 298.15},
            },
            "molecule": {
                "atoms": ["O", "H", "H"],
                "coords": [[0, 0, 0.12], [0, 0.75, -0.47], [0, -0.75, -0.47]],
                "charge": 0,
                "multiplicity": 1,
            },
        },
    }


def _finish(job_dir, attempt, result, trajectory=None, name="trajectory.json"):
    d = job_dir / attempt
    d.mkdir(parents=True, exist_ok=True)
    (d / "result.json").write_text(json.dumps(result))
    if trajectory is not None:
        (d / name).write_text(json.dumps(trajectory))
    return d


_OPT_TRAJ = {
    "atoms": ["O", "H", "H"],
    "charge": 0,
    "multiplicity": 1,
    "steps": [
        {"coords": [[0, 0, 0.1], [0, 0.7, -0.4], [0, -0.7, -0.4]], "energy": -76.3},
        {
            "coords": [[0, 0, 0.12], [0, 0.76, -0.47], [0, -0.76, -0.47]],
            "energy": -76.4,
        },
    ],
}


@needs_posix
class TestPresets:
    def _write(self, path, presets):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(presets))

    def test_shared_preset_fills_settings_and_flags_override(self, cluster):
        self._write(
            cluster.shared / "presets.json",
            {
                "_comment": "ignored",
                "lab4-ir": {
                    "description": "Lab 4 Part II",
                    "calc": "frequency",
                    "method": "B3LYP",
                    "basis": "6-31G*",
                    "preopt": True,
                },
            },
        )
        r = cluster.run("submit", "water.xyz", "--preset", "lab4-ir", "--job-name", "a")
        assert r.returncode == 0, r.stderr
        req = _request_of(cluster.staging / "a")
        assert (req["calc_type"], req["method"], req["basis"]) == (
            "frequency",
            "B3LYP",
            "6-31G*",
        )
        assert req["options"]["preopt_before_run"] is True

        r = cluster.run(
            "submit",
            "water.xyz",
            "--preset",
            "lab4-ir",
            "--basis",
            "STO-3G",
            "--no-preopt",
            "--job-name",
            "b",
        )
        assert r.returncode == 0, r.stderr
        req = _request_of(cluster.staging / "b")
        assert req["basis"] == "STO-3G"
        assert "preopt_before_run" not in req["options"]

    def test_user_presets_override_shared_ones(self, cluster):
        self._write(cluster.shared / "presets.json", {"p": {"calc": "single_point"}})
        self._write(
            cluster.home / ".quantui" / "batch-presets.json",
            {"p": {"calc": "geometry_opt", "method": "RHF", "basis": "STO-3G"}},
        )
        r = cluster.run("submit", "water.xyz", "--preset", "p", "--job-name", "x")
        assert r.returncode == 0, r.stderr
        assert _request_of(cluster.staging / "x")["calc_type"] == "geometry_opt"

    def test_unknown_preset_lists_the_available_ones(self, cluster):
        self._write(
            cluster.shared / "presets.json", {"lab1-opt": {"calc": "geometry_opt"}}
        )
        r = cluster.run("submit", "water.xyz", "--preset", "lab9")
        assert r.returncode == 2
        assert "lab1-opt" in r.stderr
        assert cluster.log("sbatch.log") == ""

    def test_presets_command_and_bad_keys(self, cluster):
        self._write(
            cluster.shared / "presets.json",
            {
                "lab1-opt": {
                    "description": "Lab 1 optimizations",
                    "calc": "geometry_opt",
                    "method": "B3LYP",
                    "basis": "6-31G*",
                    "colour": "red",
                }
            },
        )
        r = cluster.run("presets")
        assert "lab1-opt" in r.stdout and "Lab 1 optimizations" in r.stdout
        assert "calc=geometry_opt" in r.stdout
        assert "unknown keys ['colour']" in r.stderr
        assert "unknown keys" in cluster.run("check").stdout


@needs_posix
class TestChainedJobs:
    def _opt_job(self, cluster, name="opt"):
        r = cluster.run(
            "submit",
            "water.xyz",
            "--calc",
            "geometry_opt",
            "--method",
            "RHF",
            "--basis",
            "STO-3G",
            "--job-name",
            name,
        )
        assert r.returncode == 0, r.stderr
        return cluster.staging / name

    def test_from_a_running_job_waits_for_it(self, cluster):
        src = self._opt_job(cluster)
        cluster.set_queue(f"1001|RUNNING|{src / 'submit.slurm'}")
        r = cluster.run(
            "submit", "--from", "opt", "--calc", "frequency", "--job-name", "f"
        )
        assert r.returncode == 0, r.stderr
        assert "starts after job 1001 succeeds" in r.stdout
        assert (
            cluster.log("sbatch.log")
            .splitlines()[-1]
            .startswith(
                "--parsable --dependency=afterok:1001 --kill-on-invalid-dep=yes "
            )
        )
        req = _request_of(cluster.staging / "f")
        assert req["run_context"]["geometry_from"] == str(src)
        assert (req["method"], req["basis"]) == ("RHF", "STO-3G")  # inherited
        assert req["molecule"]["atoms"] == ["O", "H", "H"]

    def test_from_a_bare_name_inside_the_job_root_stores_an_absolute_path(
        self, cluster
    ):
        # Run inside the staging root, "opt" names the folder relative to
        # the working directory; the chained job runs in its own attempt
        # folder, where that relative name does not exist (NCShare, 0.11.1).
        src = self._opt_job(cluster)
        _finish(src, "attempt-01_job1001", {"calc_type": "geometry_opt"}, _OPT_TRAJ)
        r = cluster.run(
            "submit",
            "--from",
            "opt",
            "--calc",
            "frequency",
            "--job-name",
            "f",
            cwd=cluster.staging,
        )
        assert r.returncode == 0, r.stderr
        stored = _request_of(cluster.staging / "f")["run_context"]["geometry_from"]
        assert os.path.isabs(stored)
        assert Path(stored) == src
        assert (Path(stored) / "request.json").is_file()

    def test_from_keeps_a_symlinked_job_root_unresolved(self, cluster, tmp_path):
        # A root reached through a symlink (/work) may be bound into the
        # image only under that name: keep it as the shell's $PWD names it.
        real = tmp_path / "real-work"
        link = tmp_path / "work"
        root_env = {"QUANTUI_STAGING_DIR": str(link / "jobs")}
        (real / "jobs").mkdir(parents=True)
        link.symlink_to(real, target_is_directory=True)
        r = cluster.submit_water(
            "--calc", "geometry_opt", "--job-name", "opt", extra_env=root_env
        )
        assert r.returncode == 0, r.stderr
        src = link / "jobs" / "opt"
        _finish(src, "attempt-01_job1001", {"calc_type": "geometry_opt"}, _OPT_TRAJ)
        r = cluster.run(
            "submit",
            "--from",
            "opt",
            "--calc",
            "frequency",
            "--job-name",
            "f",
            extra_env=dict(root_env, PWD=str(link / "jobs")),
            cwd=link / "jobs",
        )
        assert r.returncode == 0, r.stderr
        req = _request_of(src.parent / "f")
        assert req["run_context"]["geometry_from"] == str(src)
        # The job root is outside $HOME: the source folder is bound too.
        script = (src.parent / "f" / "submit.slurm").read_text()
        assert f"--bind {src}:{src}" in script
        assert f"--bind {src.parent / 'f'}:{src.parent / 'f'}" in script

    def test_from_a_finished_job_runs_now(self, cluster):
        src = self._opt_job(cluster)
        _finish(src, "attempt-01_job1001", {"calc_type": "geometry_opt"}, _OPT_TRAJ)
        r = cluster.run(
            "submit", "--from", "opt", "--calc", "frequency", "--job-name", "f"
        )
        assert r.returncode == 0, r.stderr
        assert "--dependency" not in cluster.log("sbatch.log").splitlines()[-1]

    def test_from_refuses_jobs_without_an_optimized_geometry(self, cluster):
        assert cluster.submit_water("--job-name", "sp").returncode == 0
        r = cluster.run("submit", "--from", "sp", "--calc", "frequency")
        assert r.returncode == 1 and "does not optimize the geometry" in r.stderr

    def test_from_refuses_a_failed_job(self, cluster):
        self._opt_job(cluster)
        cluster.set_sacct("1001", "1001|FAILED|00:01:00|\n")
        r = cluster.run("submit", "--from", "opt", "--calc", "frequency")
        assert (
            r.returncode == 1
            and "no finished result" in r.stderr
            and "FAILED" in r.stderr
        )

    # audit HPC-7: the chained job keeps the source's solvent, and an
    # unconverged optimization is not a starting point.
    def _solvated_opt(self, cluster):
        src = self._opt_job_with(cluster, "--solvent", "Water")
        _finish(
            src,
            "attempt-01_job1001",
            {"calc_type": "geometry_opt", "converged": True},
            _OPT_TRAJ,
        )
        return src

    def _opt_job_with(self, cluster, *extra, name="opt"):
        r = cluster.run(
            "submit",
            "water.xyz",
            "--calc",
            "geometry_opt",
            "--method",
            "RHF",
            "--basis",
            "STO-3G",
            "--job-name",
            name,
            *extra,
        )
        assert r.returncode == 0, r.stderr
        return cluster.staging / name

    def test_from_inherits_the_source_solvent(self, cluster):
        self._solvated_opt(cluster)
        r = cluster.run(
            "submit", "--from", "opt", "--calc", "frequency", "--job-name", "f"
        )
        assert r.returncode == 0, r.stderr
        assert _request_of(cluster.staging / "f")["solvent"] == "Water"
        assert "solvent Water taken from opt" in r.stderr

    def test_no_solvent_runs_gas_phase(self, cluster):
        self._solvated_opt(cluster)
        r = cluster.run(
            "submit",
            "--from",
            "opt",
            "--calc",
            "frequency",
            "--no-solvent",
            "--job-name",
            "f",
        )
        assert r.returncode == 0, r.stderr
        assert _request_of(cluster.staging / "f")["solvent"] is None

    def test_inherited_solvent_on_a_gas_phase_only_calc_needs_a_choice(self, cluster):
        self._solvated_opt(cluster)
        r = cluster.run("submit", "--from", "opt", "--calc", "nmr")
        assert r.returncode == 1 and "--no-solvent" in r.stderr
        r = cluster.run("submit", "--from", "opt", "--calc", "nmr", "--no-solvent")
        assert r.returncode == 0, r.stderr

    def test_solvent_and_no_solvent_conflict(self, cluster):
        r = cluster.run(
            "submit",
            "water.xyz",
            "--calc",
            "single_point",
            "--solvent",
            "Water",
            "--no-solvent",
        )
        assert r.returncode == 2

    def test_from_refuses_an_unconverged_optimization(self, cluster):
        src = self._opt_job(cluster)
        _finish(
            src,
            "attempt-01_job1001",
            {"calc_type": "geometry_opt", "converged": False},
            _OPT_TRAJ,
        )
        r = cluster.run("submit", "--from", "opt", "--calc", "frequency")
        assert r.returncode == 1 and "did not converge" in r.stderr

    def test_from_with_files_is_a_usage_error(self, cluster):
        r = cluster.run("submit", "water.xyz", "--from", "opt", "--calc", "frequency")
        assert r.returncode == 2


class TestFinalGeometry:
    def _job(self, tmp_path, calc, options=None):
        job = tmp_path / "job"
        job.mkdir()
        (job / "request.json").write_text(
            json.dumps({"calc_type": calc, "options": options or {}})
        )
        return job

    def test_geometry_opt_uses_the_last_trajectory_step(self, tmp_path):
        from quantui.backends.batch_chain import final_geometry

        job = self._job(tmp_path, "geometry_opt")
        _finish(job, "attempt-01_job1", {}, _OPT_TRAJ)
        geo = final_geometry(job)
        assert geo["coords"] == _OPT_TRAJ["steps"][-1]["coords"]
        assert geo["source"] == "job/attempt-01_job1"

    def test_geometry_opt_prefers_the_recorded_final_molecule(self, tmp_path):
        # B2.3: result.json's final_molecule wins over the trajectory file.
        from quantui.backends.batch_chain import final_geometry

        job = self._job(tmp_path, "geometry_opt")
        final = {
            "atoms": ["O", "H", "H"],
            "coords": [[1, 1, 1], [1, 2, 1], [2, 1, 1]],
            "charge": 0,
            "multiplicity": 1,
        }
        _finish(job, "attempt-01_job1", {"final_molecule": final}, _OPT_TRAJ)
        geo = final_geometry(job)
        assert geo["atoms"] == final["atoms"] and geo["coords"] == final["coords"]

    def test_newest_finished_attempt_wins(self, tmp_path):
        from quantui.backends.batch_chain import final_geometry

        job = self._job(tmp_path, "geometry_opt")
        _finish(job, "attempt-01_job1", {}, _OPT_TRAJ)
        newer = json.loads(json.dumps(_OPT_TRAJ))
        newer["steps"][-1]["coords"][0] = [9, 9, 9]
        _finish(job, "attempt-02_job2", {}, newer)
        (job / "attempt-03_job3").mkdir()  # unfinished: no result.json
        assert final_geometry(job)["coords"][0] == [9, 9, 9]

    def test_frequency_uses_preopt_then_its_own_molecule(self, tmp_path):
        from quantui.backends.batch_chain import final_geometry

        job = self._job(tmp_path, "frequency")
        _finish(job, "attempt-01_job1", _freq_result())
        assert final_geometry(job)["atoms"] == ["O", "H", "H"]

    def test_pes_scan_trajectory_is_never_used(self, tmp_path):
        from quantui.backends.batch_chain import final_geometry

        job = self._job(tmp_path, "pes_scan")
        _finish(job, "attempt-01_job1", {}, _OPT_TRAJ)  # scan points, not a minimum
        with pytest.raises(ValueError, match="did not optimize"):
            final_geometry(job)
        _finish(job, "attempt-01_job1", {}, _OPT_TRAJ, name="preopt_trajectory.json")
        assert final_geometry(job)["coords"] == _OPT_TRAJ["steps"][-1]["coords"]

    def test_unconverged_optimization_is_refused_at_run_time(self, tmp_path):
        # audit HPC-7: afterok lets the chained job start after an
        # unconverged optimization (the worker exits 0); the worker refuses.
        from quantui.backends.batch_chain import final_geometry

        job = self._job(tmp_path, "geometry_opt")
        _finish(job, "attempt-01_job1", {"converged": False}, _OPT_TRAJ)
        with pytest.raises(ValueError, match="did not converge"):
            final_geometry(job)
        _finish(job, "attempt-02_job2", {"converged": True}, _OPT_TRAJ)
        assert final_geometry(job)["source"] == "job/attempt-02_job2"

    def test_no_finished_attempt(self, tmp_path):
        from quantui.backends.batch_chain import final_geometry

        job = self._job(tmp_path, "geometry_opt")
        with pytest.raises(ValueError, match="no finished attempt"):
            final_geometry(job)

    def test_worker_starts_from_the_source_geometry(self, tmp_path, monkeypatch, roots):
        from quantui.backends import worker

        src = self._job(tmp_path, "geometry_opt")
        _finish(src, "attempt-01_job1", {}, _OPT_TRAJ)
        job = tmp_path / "freq"
        job.mkdir()
        request = {
            "request_id": "chain-1",
            "calc_type": "single_point",
            "method": "RHF",
            "basis": "STO-3G",
            "charge": 0,
            "multiplicity": 1,
            "molecule": {"atoms": ["O", "H", "H"], "coords": [[0, 0, 0]] * 3},
            "run_context": {"geometry_from": str(src)},
        }
        (job / "request.json").write_text(json.dumps(request))
        seen = {}

        def fake_runner(req, staging_dir, log_stream):
            seen["coords"] = req.molecule["coords"]
            raise RuntimeError("stop here")

        monkeypatch.setattr(worker, "_run_single_point", fake_runner)
        worker.run_worker_request(job / "request.json")
        assert seen["coords"] == _OPT_TRAJ["steps"][-1]["coords"]
        assert "final geometry of job/attempt-01_job1" in (job / "live.log").read_text(
            encoding="utf-8"
        )

    def test_worker_finds_a_bare_source_name_beside_its_job(
        self, tmp_path, monkeypatch, roots
    ):
        # Jobs queued by an older launcher name the source folder relative
        # to the job root ("job"); the worker runs in an attempt folder.
        from quantui.backends import worker

        src = self._job(tmp_path, "geometry_opt")
        _finish(src, "attempt-01_job1", {}, _OPT_TRAJ)
        job = tmp_path / "freq"
        attempt = job / "attempt-01_job2"
        attempt.mkdir(parents=True)
        request = {
            "request_id": "chain-3",
            "calc_type": "single_point",
            "method": "RHF",
            "basis": "STO-3G",
            "charge": 0,
            "multiplicity": 1,
            "molecule": {"atoms": ["O", "H", "H"], "coords": [[0, 0, 0]] * 3},
            "run_context": {"geometry_from": "job"},
        }
        (job / "request.json").write_text(json.dumps(request))
        monkeypatch.chdir(attempt)
        seen = {}

        def fake_runner(req, staging_dir, log_stream):
            seen["coords"] = req.molecule["coords"]
            raise RuntimeError("stop here")

        monkeypatch.setattr(worker, "_run_single_point", fake_runner)
        worker.run_worker_request(job / "request.json", attempt_dir=attempt)
        assert seen["coords"] == _OPT_TRAJ["steps"][-1]["coords"]

    def test_worker_fails_clearly_when_the_source_has_no_geometry(
        self, tmp_path, roots
    ):
        from quantui.backends import worker

        src = self._job(tmp_path, "geometry_opt")  # never finished
        job = tmp_path / "freq"
        job.mkdir()
        (job / "request.json").write_text(
            json.dumps(
                {
                    "request_id": "chain-2",
                    "calc_type": "single_point",
                    "method": "RHF",
                    "basis": "STO-3G",
                    "charge": 0,
                    "multiplicity": 1,
                    "molecule": {"atoms": ["O", "H", "H"], "coords": [[0, 0, 0]] * 3},
                    "run_context": {"geometry_from": str(src)},
                }
            )
        )
        result = worker.run_worker_request(job / "request.json")
        assert result.status == "error"
        assert "no finished attempt" in result.error["user_message"]


@needs_posix
class TestQueueRestAndDuplicates:
    def test_queue_rest_lines_jobs_up_behind_the_oldest(self, cluster):
        s = cluster.staging
        s.mkdir(parents=True, exist_ok=True)
        cluster.set_queue(
            f"901|RUNNING|{s / 'b' / 'submit.slurm'}",
            f"900|RUNNING|{s / 'a' / 'submit.slurm'}",
        )
        (cluster.home / "w2.xyz").write_text(WATER_XYZ.replace("0.1173", "0.2"))
        r = cluster.submit_water()
        assert r.returncode == 1 and "--queue-rest" in r.stderr
        r = cluster.run(
            "submit",
            "water.xyz",
            "w2.xyz",
            "--calc",
            "single_point",
            "--method",
            "RHF",
            "--basis",
            "STO-3G",
            "--queue-rest",
        )
        assert r.returncode == 0, r.stderr
        lines = cluster.log("sbatch.log").splitlines()
        assert "--dependency=afterany:900" in lines[0]
        assert "--dependency=afterany:901" in lines[1]
        assert r.stdout.count("queued behind job") == 2

    def test_same_calculation_twice_is_refused_unless_again(self, cluster):
        assert cluster.submit_water().returncode == 0
        r = cluster.submit_water()
        assert r.returncode == 1
        assert "same calculation as water_sp_RHF_STO-3G" in r.stderr
        assert len(cluster.log("sbatch.log").splitlines()) == 1
        r = cluster.submit_water("--again")
        assert r.returncode == 0, r.stderr
        assert len(cluster.log("sbatch.log").splitlines()) == 2

    def test_a_failed_earlier_run_is_not_a_duplicate(self, cluster):
        assert cluster.submit_water().returncode == 0
        cluster.set_sacct("1001", "1001|FAILED|00:01:00|\n")
        assert cluster.submit_water().returncode == 0


@needs_posix
class TestRerunMore:
    def test_more_memory_doubles_or_uses_what_it_used(self, cluster):
        assert cluster.submit_water("--job-name", "big").returncode == 0
        cluster.set_sacct(
            "1001",
            "1001|OUT_OF_MEMORY|00:10:00|\n1001.batch|OUT_OF_MEMORY|00:10:00|31.5G\n",
        )
        r = cluster.run("rerun", "big", "--more-memory")
        assert r.returncode == 0, r.stderr
        # script has --mem=4G: max(2 x 4, 1.5 x 31.5 = 47.25) -> 48G
        assert "--mem=48G" in cluster.log("sbatch.log").splitlines()[-1]
        cluster.set_sacct("1002", "1002|OUT_OF_MEMORY|00:10:00|\n")
        r = cluster.run("rerun", "big", "--more-memory")
        assert "--mem=96G" in cluster.log("sbatch.log").splitlines()[-1]

    def test_more_time_steps_up_and_keeps_earlier_overrides(self, cluster):
        assert cluster.submit_water("--job-name", "slow").returncode == 0
        assert cluster.run("rerun", "slow", "--mem=20G").returncode == 0
        r = cluster.run("rerun", "slow", "--more-time")
        assert r.returncode == 0, r.stderr
        last = cluster.log("sbatch.log").splitlines()[-1]
        assert "--mem=20G" in last and "--time=01:00:00" in last  # 00:30:00 -> next
        cluster.run("rerun", "slow", "--time=05:00:00")
        cluster.run("rerun", "slow", "--more-time")
        assert "--time=08:00:00" in cluster.log("sbatch.log").splitlines()[-1]
        # Never past the longest time limit QuantUI uses (audit HPC-12).
        cluster.run("rerun", "slow", "--time=48:00:00")
        n = len(cluster.log("sbatch.log").splitlines())
        r = cluster.run("rerun", "slow", "--more-time")
        assert r.returncode == 1
        assert "longest time limit" in r.stderr
        assert len(cluster.log("sbatch.log").splitlines()) == n

    def test_more_memory_stops_at_the_site_limit(self, cluster):
        # audit HPC-12: --more-memory is clamped to QUANTUI_SLURM_MAX_MEMORY_GB.
        from quantui.backends.cluster_config import MAX_MEMORY_GB as limit

        assert cluster.submit_water("--job-name", "big").returncode == 0
        assert cluster.run("rerun", "big", f"--mem={limit - 8}G").returncode == 0
        r = cluster.run("rerun", "big", "--more-memory")
        assert r.returncode == 0, r.stderr
        assert f"--mem={limit}G" in cluster.log("sbatch.log").splitlines()[-1]
        n = len(cluster.log("sbatch.log").splitlines())
        r = cluster.run("rerun", "big", "--more-memory")
        assert r.returncode == 1
        assert f"limit is {limit} GB" in r.stderr
        assert len(cluster.log("sbatch.log").splitlines()) == n


@needs_posix
class TestResultsAndCheck:
    def test_results_summarizes_a_frequency_job(self, cluster):
        assert cluster.submit_water("--job-name", "f").returncode == 0
        _finish(cluster.staging / "f", "attempt-01_job1001", _freq_result())
        r = cluster.run("results", "f")
        assert r.returncode == 0, r.stderr
        out = r.stdout
        assert "converged:        yes" in out
        assert "-76.40000000 hartree" in out
        assert "IMAGINARY modes:  1 (48.3i cm-1)" in out
        assert "1019.0" in out and "996.0" in out
        assert "Gibbs energy" in out

    def test_results_for_tddft_and_geometry_opt(self, cluster):
        assert cluster.submit_water("--job-name", "t").returncode == 0
        _finish(
            cluster.staging / "t",
            "attempt-01_job1001",
            {
                "calc_type": "tddft",
                "converged": True,
                "energy_hartree": -76.0,
                "spectra": {
                    "uv_vis": {
                        "excitation_energies_ev": [7.5, 9.1],
                        "wavelengths_nm": [165.3, 136.2],
                        "oscillator_strengths": [0.05, 0.1],
                    }
                },
            },
        )
        assert "165.3" in cluster.run("results", "t").stdout
        assert cluster.submit_water("--job-name", "o", "--again").returncode == 0
        _finish(
            cluster.staging / "o",
            "attempt-01_job1002",
            {"calc_type": "geometry_opt", "converged": True, "n_steps": 7},
        )
        assert "submit --from o --calc frequency" in cluster.run("results", "o").stdout

    def test_results_before_the_job_finishes(self, cluster):
        assert cluster.submit_water("--job-name", "p").returncode == 0
        cluster.set_queue(f"1001|PENDING|{cluster.staging / 'p' / 'submit.slurm'}")
        r = cluster.run("results", "p")
        assert r.returncode == 1 and "no finished result yet (PENDING" in r.stdout

    def test_check_passes_on_a_working_setup_and_flags_a_missing_image(self, cluster):
        r = cluster.run("check")
        assert r.returncode == 0, r.stdout
        assert "All checks passed." in r.stdout
        r = cluster.run("check", extra_env={"QUANTUI_BATCH_IMAGE": "/nope.sif"})
        assert r.returncode == 1 and "[FAIL] image /nope.sif" in r.stdout

    def test_check_shows_fix_hints_only_under_failures(self, cluster):
        hint = "ask your instructor: the course image is missing or unreadable"
        r = cluster.run("check")
        assert "[ok  ] image " in r.stdout and hint not in r.stdout
        assert "needs 3.6 or newer" not in r.stdout
        r = cluster.run("check", extra_env={"QUANTUI_BATCH_IMAGE": "/nope.sif"})
        assert f"[FAIL] image /nope.sif\n         {hint}" in r.stdout


@needs_posix
class TestTagAndSolvent:
    def test_transition_state_jobs(self, cluster):
        # TS.5: a post-HF method is refused before anything queues; PCM is
        # accepted and the job folder is tagged "ts".
        r = cluster.run(
            "submit", "water.xyz", "--calc", "transition_state", "--method", "MP2"
        )
        assert r.returncode != 0 and "analytic gradients" in r.stderr
        r = cluster.run(
            "submit",
            "water.xyz",
            "--calc",
            "transition_state",
            "--method",
            "B3LYP",
            "--basis",
            "STO-3G",
            "--solvent",
            "water",
        )
        assert r.returncode == 0, r.stderr
        (job,) = [d for d in cluster.staging.iterdir() if "_ts_" in d.name]
        req = json.loads((job / "request.json").read_text())
        assert req["calc_type"] == "transition_state" and req["solvent"] == "Water"

    def test_every_job_is_tagged_quantui(self, cluster):
        from quantui.backends import cluster_config as cfg

        assert "#SBATCH --comment=quantui" in cfg.SLURM_SCRIPT_TEMPLATE
        assert cluster.submit_water("--job-name", "t").returncode == 0
        assert (
            "#SBATCH --comment=quantui"
            in (cluster.staging / "t" / "submit.slurm").read_text()
        )

    def test_solvent_is_normalised_and_refused_where_unsupported(self, cluster):
        r = cluster.submit_water("--solvent", "water", "--job-name", "w")
        assert r.returncode == 0, r.stderr
        assert _request_of(cluster.staging / "w")["solvent"] == "Water"
        # PCM TD-DFT (CHEM-3200 Trio C step 3) runs in batch since B2.2 ...
        r = cluster.run(
            "submit",
            "water.xyz",
            "--calc",
            "tddft",
            "--solvent",
            "Water",
            "--job-name",
            "td",
        )
        assert r.returncode == 0, r.stderr
        assert _request_of(cluster.staging / "td")["solvent"] == "Water"
        # ... while NMR stays gas-phase only.
        r = cluster.run("submit", "water.xyz", "--calc", "nmr", "--solvent", "Water")
        assert r.returncode == 1 and "drop --solvent" in r.stderr
        r = cluster.submit_water("--solvent", "Seawater")
        assert r.returncode == 1 and "unknown solvent" in r.stderr

    def test_quantui_submit_refuses_the_same(self, roots, water):
        rc, _out, err = _capture(
            ["submit", str(water), "--dry-run", "--calc", "nmr", "--solvent", "Water"]
        )
        assert rc == 1 and "drop --solvent" in err

    def test_solvent_calc_types_match_the_worker(self):
        from quantui.backends import worker
        from quantui.backends.batch_input import SOLVENT_CALC_TYPES

        assert worker._SOLVENT_SUPPORTED_CALC_TYPES == SOLVENT_CALC_TYPES


# ---------------------------------------------------------------------------
# History pickup when the app starts
# ---------------------------------------------------------------------------


class TestStartupIngest:
    def _app(self, registry):
        from types import SimpleNamespace

        return SimpleNamespace(_job_registry=registry, _slurm_active_request_id=None)

    def test_prepared_job_attempt_reaches_history_without_slurm(
        self, tmp_path, monkeypatch, water
    ):
        from unittest.mock import patch

        from quantui.app_slurm import ingest_finished_jobs_on_startup
        from quantui.backends.slurm import SlurmBackend
        from tests.slurm_ingest_helpers import patch_results_root, sample_payload

        monkeypatch.setenv("QUANTUI_JOBS_DIR", str(tmp_path / "jobs"))
        results = patch_results_root(tmp_path, monkeypatch)
        registry = JobRegistry(
            jobs_root=tmp_path / "jobs", staging_root=tmp_path / "staging"
        )
        req, _ = request_from_xyz(
            water, calc_type="single_point", method="RHF", basis="STO-3G"
        )
        record = SlurmBackend(registry=registry, use_apptainer=False).prepare(
            req, job_name="h2o"
        )
        attempt = Path(record.job_dir) / "attempt-01_job4242"
        attempt.mkdir()
        (attempt / "result.json").write_text(json.dumps(sample_payload("single_point")))

        app = self._app(registry)
        with (
            patch("quantui.app_slurm.is_slurm_available", return_value=False),
            patch("quantui.app_runflow.refresh_results_browser") as refresh,
        ):
            assert len(ingest_finished_jobs_on_startup(app)) == 1
            assert ingest_finished_jobs_on_startup(app) == []  # never twice
        assert refresh.call_count == 1
        assert len(list(results.iterdir())) == 1

    def test_history_refresh_saves_jobs_finished_since_start(
        self, tmp_path, monkeypatch, water
    ):
        # B2.10: a batch job that finishes while the app is open reaches
        # History on the History tab's Refresh, not only at the next start.
        from unittest.mock import MagicMock, patch

        from quantui.app_runflow import on_past_refresh
        from quantui.backends.slurm import SlurmBackend
        from tests.slurm_ingest_helpers import patch_results_root, sample_payload

        monkeypatch.setenv("QUANTUI_JOBS_DIR", str(tmp_path / "jobs"))
        results = patch_results_root(tmp_path, monkeypatch)
        registry = JobRegistry(
            jobs_root=tmp_path / "jobs", staging_root=tmp_path / "staging"
        )
        req, _ = request_from_xyz(
            water, calc_type="single_point", method="RHF", basis="STO-3G"
        )
        record = SlurmBackend(registry=registry, use_apptainer=False).prepare(
            req, job_name="h2o"
        )
        app = self._app(registry)
        app._refresh_results_browser = MagicMock()
        with (
            patch("quantui.app_slurm.is_slurm_available", return_value=False),
            patch("quantui.app_runflow.refresh_results_browser"),
        ):
            on_past_refresh(app, None)  # nothing finished yet
            assert not results.exists() or not any(results.iterdir())
            attempt = Path(record.job_dir) / "attempt-01_job4243"
            attempt.mkdir()
            (attempt / "result.json").write_text(
                json.dumps(sample_payload("single_point"))
            )
            on_past_refresh(app, None)
        assert len(list(results.iterdir())) == 1
        assert app._refresh_results_browser.call_count == 2

    def test_no_registry_means_nothing_is_created(self, tmp_path, monkeypatch):
        from quantui.app_slurm import ingest_finished_jobs_on_startup

        jobs = tmp_path / "jobs"
        monkeypatch.setenv("QUANTUI_JOBS_DIR", str(jobs))
        assert ingest_finished_jobs_on_startup(object()) == []
        assert not jobs.exists()


class TestLauncherRequestIdReuse:
    """audit HPC-4: a reused request id must not overwrite a job's record."""

    def test_same_request_twice_gets_two_records(self, launcher, roots, water):
        argv = [str(water), "--calc", "single_point"]
        req, _ = launcher.build_request(water, _args(launcher, argv), {})
        res = launcher.resolve_resources(req, _args(launcher, argv))
        first_id = req["request_id"]
        launcher.prepare_job(dict(req), res, "jobA", None, launcher.TEST_IMAGE)
        again = json.loads(json.dumps(req))
        script = launcher.prepare_job(again, res, "jobA", None, launcher.TEST_IMAGE)

        assert again["request_id"] != first_id
        assert again["request_id"].startswith(first_id + "-")
        assert again["run_context"]["source_request_id"] == first_id
        records = sorted(p.name for p in (roots / "jobs").glob("*.json"))
        assert records == sorted([first_id + ".json", again["request_id"] + ".json"])
        first = json.loads((roots / "jobs" / (first_id + ".json")).read_text())
        assert first["job_dir"] != str(script.parent)
        assert _request_of(script.parent)["request_id"] == again["request_id"]
