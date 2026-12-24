# Engine parity: QuantUI vs the raw engines

Does a student get, through QuantUI, the numbers the engine itself gives?
Each case here runs one calculation twice and compares every reported value:

1. **Through QuantUI**, the way the app does it: the engine layer
   (`quantui.engines.run_calc`), the app's follow-up single point after an
   optimization, `save_result` / `load_result` (`quantui_side.py`).
2. **Through the engine on its own**, from an input written by hand in
   `raw/`, run as a separate program, with its own output parsed.

| Engine | Raw reference (`raw/`) | Cases |
| --- | --- | --- |
| PySCF | `quantui xcheck` recipes (`quantui/xcheck/reference.py`, PySCF's public API) | every xcheck PySCF case |
| Psi4 | the `psi4` program on a Psi4 input file | SP (HF, UHF, DFT, open-shell DFT, MP2, CCSD(T), D3), optimization, frequencies + thermochemistry |
| Quantum ESPRESSO | `pw.x` + `dos.x` on `ibrav` inputs, SSSP efficiency table copied from its source | Si bands + DOS, Al DOS (metal), GaAs bands, ferromagnetic Fe |
| xTB | the `xtb` program (QuantUI runs tblite) | GFN2/GFN1 SP incl. a doublet, optimizations, frequencies + thermochemistry |
| PyFock | a PyFock script in an isolated (`python -I`) interpreter | PBE/def2-SVP SP and optimization |

The `raw/` modules must not import QuantUI; `test_parity_static.py` checks
that in every CI run, so a QuantUI bug cannot also sit in the reference.

## Run it

The suite is off unless asked for (it runs real calculations):

```bash
QUANTUI_RUN_PARITY=1 pytest tests/parity -n0                 # quick tier
QUANTUI_RUN_PARITY=1 QUANTUI_PARITY_TIER=full pytest tests/parity -n0 -k qe
QUANTUI_RUN_PARITY=1 QUANTUI_PARITY_REPORT=report pytest tests/parity -n0
```

With `QUANTUI_PARITY_REPORT=<empty folder>` every compared quantity is
written to `rows.jsonl` there, and `parity.md` / `parity.json` are built at
the end (after an `-n auto` run: `python -m tests.parity.compare <folder>`).
Each engine's tests skip when that engine is missing. A conda-forge env with
everything: `python=3.11 psi4 dftd3-python pyscf pyscf-dispersion qe=7.5 sssp
xtb`, then `pip install -e ".[pyscf,ase,dev,pyfock,tblite]"`.

In CI, `.github/workflows/engine-parity.yml` (`Engine parity (optional)`)
runs one job per engine: weekly (full tier), from the Actions tab (pick
engines and tier), and on pull requests labelled `engine-parity` (quick
tier). It is not a required check. The table is on the run page and in the
`parity-<engine>` artifact.

## Tolerances and allowances

Tolerances are in `compare.py`, one per quantity; change one only with a
reason in the commit message. A difference QuantUI makes on purpose is an
*allowance* on that one check, with its reason, never a wider tolerance.
Current allowance: the rotational symmetry number, where QuantUI takes sigma
from its point group at a 0.01 Å tolerance and Psi4's strict detection may
find a lower group for a slightly distorted input (S and G are then re-based
to QuantUI's sigma before comparing).

Conventions stated in the raw inputs, so that both sides compute the same
model: spherical basis functions, exact integrals and conventional MP2/CC for
Psi4; SSSP efficiency cutoffs, MV smearing of 0.01 Ry and k-grids from a
0.20 Å⁻¹ (SCF) / 0.10 Å⁻¹ (DOS) spacing for pw.x (QuantUI's own choices are
also checked against these); dos.x's `degauss` = √2 × QuantUI's Gaussian
sigma; plain RRHO thermochemistry for xtb (`$thermo sthr=0`).
