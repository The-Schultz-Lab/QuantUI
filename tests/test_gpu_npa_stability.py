"""NPA charges and SCF stability on a GPU-offloaded run.

The NCShare H200 verification (xcheck quick/pyscf, 2026-12-27) found both
missing on the GPU path:

- gpu4pyscf returns densities as ``CPArrayWithTag``, a ``cupy.ndarray``
  subclass defined in ``gpu4pyscf.lib.cupy_helper``. The host-copy helpers
  tested ``type(arr).__module__.startswith("cupy")``, missed it, and
  ``numpy.asarray`` raised, so NPA charges came back ``None``.
- ``stability_check`` was skipped outright on GPU runs.

There is no GPU here: stand-in classes reproduce both shapes.
"""

import io
from unittest.mock import patch

import numpy as np
import pytest

from quantui.gpu_offload import is_device_array

# A CuPy-like array (CuPy's own class lives in cupy._core.core) and the
# gpu4pyscf subclass that broke the old module-name test.
CupyLike = type(
    "ndarray",
    (),
    {
        "__module__": "cupy._core.core",
        "__init__": lambda self, a: setattr(self, "_a", np.asarray(a, dtype=float)),
        "get": lambda self: self._a,
        "__array__": lambda self, *a, **k: (_ for _ in ()).throw(
            TypeError("Implicit conversion to a NumPy array is not allowed.")
        ),
    },
)
Tagged = type(
    "CPArrayWithTag", (CupyLike,), {"__module__": "gpu4pyscf.lib.cupy_helper"}
)


class TestIsDeviceArray:
    def test_cupy_and_its_subclasses(self):
        assert is_device_array(CupyLike([1.0]))
        assert is_device_array(Tagged([1.0]))

    def test_host_objects(self):
        assert not is_device_array(np.zeros(2))
        assert not is_device_array([1.0])
        assert not is_device_array(None)

    def test_host_copy_helpers_accept_tagged(self):
        from quantui.population_analysis import _host
        from quantui.raman_calc import _to_host
        from quantui.session_calc import _host_array

        for fn in (_host, _to_host, _host_array):
            out = fn(Tagged([[1.0, 2.0]]))
            assert isinstance(out, np.ndarray) and out.tolist() == [[1.0, 2.0]]


class FakeGPU:
    """A real CPU SCF behind gpu4pyscf's surface: tagged densities, to_cpu()."""

    def __init__(self, cpu, calls):
        object.__setattr__(self, "_cpu", cpu)
        object.__setattr__(self, "calls", calls)

    def __getattr__(self, name):
        return getattr(self._cpu, name)

    def __setattr__(self, name, value):
        setattr(self._cpu, name, value)

    def make_rdm1(self, *args, **kwargs):
        return Tagged(self._cpu.make_rdm1(*args, **kwargs))

    def to_cpu(self):
        self.calls.append("to_cpu")
        return self._cpu


def _run(atoms, coords, method, basis, **kw):
    from quantui import Molecule
    from quantui.session_calc import run_in_session

    calls: list = []

    def fake_try_to_gpu(mf, method_upper):
        return FakeGPU(mf, calls), True, "Fake H200"

    with patch("quantui.gpu_offload.try_to_gpu", side_effect=fake_try_to_gpu):
        r = run_in_session(
            Molecule(atoms, coords),
            method,
            basis,
            verbose=0,
            progress_stream=io.StringIO(),
            **kw,
        )
    return r, calls


@pytest.fixture
def pyscf():
    return pytest.importorskip("pyscf")


WATER = (
    ["O", "H", "H"],
    [[0.0, 0.0, 0.1173], [0.0, 0.7572, -0.4692], [0.0, -0.7572, -0.4692]],
)
H2_STRETCHED = (["H", "H"], [[0.0, 0.0, 0.0], [0.0, 0.0, 2.5]])


class TestGpuRun:
    def test_npa_charges_reported(self, pyscf):
        r, _ = _run(*WATER, "RHF", "STO-3G")
        assert r.gpu_used is True
        assert r.npa_charges is not None and len(r.npa_charges) == 3
        assert abs(sum(r.npa_charges)) < 1e-6
        assert r.npa_charges[0] < 0 < r.npa_charges[1]

    def test_stability_checked_on_a_cpu_copy(self, pyscf):
        r, calls = _run(*H2_STRETCHED, "RHF", "6-31G", stability_check=True)
        st = r.scf_stability
        assert st["checked"] is True
        assert st["external_stable"] is False
        assert st["unrestricted_energy_hartree"] < r.energy_hartree
        assert st["unrestricted_spin_square"] > 0.5
        assert "to_cpu" in calls
        assert r.gpu_used is True

    def test_stable_case_keeps_the_gpu_result(self, pyscf):
        r, _ = _run(*WATER, "RHF", "STO-3G", stability_check=True)
        assert r.scf_stability["checked"] is True
        assert r.scf_stability["internal_stable"] is True
        assert r.scf_stability["external_stable"] is True
