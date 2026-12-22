"""QuantUI + Quantum ESPRESSO image (quantui-qe.def), DEC-040.

Text checks only; no Apptainer build. The real build and the NCShare run are
local/HPC checks (roadmap 63, QE.8e).
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
QE_DEF = REPO / "apptainer" / "quantui-qe.def"
CPU_DEF = REPO / "apptainer" / "quantui.def"
BUILD_QE = REPO / "apptainer" / "build-qe.sh"


def _section(text: str, name: str) -> str:
    m = re.search(rf"^{re.escape(name)}\s*$", text, re.M)
    assert m is not None, f"no {name} section"
    rest = text[m.end() :]
    nxt = re.search(r"^%[a-z]+\s*$", rest, re.M)
    return rest[: nxt.start()] if nxt else rest


@pytest.fixture(scope="module")
def qe_def() -> str:
    return QE_DEF.read_text(encoding="utf-8")


class TestLayeredOnMolecularImage:
    def test_bootstraps_from_local_quantui_sif(self, qe_def):
        assert re.search(r"^Bootstrap:\s*localimage\s*$", qe_def, re.M)
        assert re.search(r"^From:\s*quantui\.sif\s*$", qe_def, re.M)

    def test_keeps_base_runscript_and_files(self, qe_def):
        # The app, notebooks and launch modes come from quantui.sif unchanged.
        for section in ("%runscript", "%files", "%startscript"):
            assert not re.search(rf"^{section}\s*$", qe_def, re.M), section


class TestQeEnv:
    def test_pinned_in_its_own_env(self, qe_def):
        post = _section(qe_def, "%post")
        assert "mamba create -y -p /opt/qe" in post
        assert "-n quantui" not in post and "envs/quantui" not in post
        for pin in ('"qe=7.5"', '"sssp=1.1.2"', '"openmpi=5"'):
            assert pin in post
        assert "--override-channels -c conda-forge" in post

    def test_pw_and_pseudos_by_env_var_not_path(self, qe_def):
        env = _section(qe_def, "%environment")
        assert re.search(
            r'export\s+QUANTUI_PW_COMMAND="\$\{QUANTUI_PW_COMMAND:-/opt/qe/bin/pw\.x\}"',
            env,
        )
        assert re.search(
            r'export\s+QUANTUI_PSEUDO_DIR="\$\{QUANTUI_PSEUDO_DIR:-/opt/qe/share/sssp/efficiency\}"',
            env,
        )
        # /opt/qe/bin holds its own mpirun; it must not shadow the app env.
        assert not re.search(r"export\s+PATH=.*/opt/qe", env)

    def test_every_export_is_an_overridable_default(self, qe_def):
        env = _section(qe_def, "%environment")
        exports = re.findall(r"export\s+(\w+)=(\S+)", env)
        assert exports
        for name, value in exports:
            assert value.startswith(f'"${{{name}:-'), (name, value)

    def test_container_mpi_settings(self, qe_def):
        env = _section(qe_def, "%environment")
        assert "OMPI_MCA_btl_sm_single_copy_mechanism" in env
        assert "PRTE_MCA_rmaps_default_mapping_policy" in env

    def test_image_test_checks_qe_found_and_sibling_mpirun(self, qe_def):
        test = _section(qe_def, "%test")
        assert "qe_status" in test
        assert "/opt/qe/bin/mpirun" in test


class TestMolecularImageHint:
    def test_cpu_image_points_to_qe_image(self):
        env = _section(CPU_DEF.read_text(encoding="utf-8"), "%environment")
        m = re.search(r'export\s+QUANTUI_QE_HINT="\$\{QUANTUI_QE_HINT:-([^}]*)\}"', env)
        assert m is not None
        assert "quantui-qe.sif" in m.group(1)

    def test_cpu_image_has_no_qe(self):
        post = _section(CPU_DEF.read_text(encoding="utf-8"), "%post")
        assert not re.search(r"\bqe=|\bsssp\b|pw\.x", post)


class TestBuildScript:
    def test_requires_base_image_and_uses_qe_def(self):
        text = BUILD_QE.read_text(encoding="utf-8")
        assert 'DEF="apptainer/quantui-qe.def"' in text
        assert 'BASE_SIF="quantui.sif"' in text
        assert "bash apptainer/build.sh" in text  # tells you to build the base
        assert "_build_env.sh" in text
        assert "-m qe" in text
