# Crystals with Quantum ESPRESSO (preview)

QuantUI can run **periodic plane-wave DFT** on crystals with
[Quantum ESPRESSO](https://www.quantum-espresso.org/) (`pw.x`): the SCF total
energy, the **band structure** along the standard high-symmetry path, and the
**density of states**, from the app's **Crystals** tab or from Python.

## Install

Quantum ESPRESSO is a separate program. On Linux, macOS or WSL, install it
with the SSSP pseudopotential library from conda-forge, in the same
environment as QuantUI:

```bash
conda install -c conda-forge qe sssp
```

QuantUI finds `pw.x` on `PATH` and the pseudopotentials in
`<env>/share/sssp/efficiency`. To use others, set:

| Variable | Meaning |
| --- | --- |
| `QUANTUI_PW_COMMAND` | The pw.x command, e.g. `mpirun -np 4 pw.x` |
| `QUANTUI_PSEUDO_DIR` | A folder of UPF pseudopotential files |
| `QUANTUI_DISABLE_QE` | Set to `1` to hide the engine |
| `QUANTUI_QE_HINT` | Text the Crystals tab shows when pw.x is missing, in place of the install line (set by a site) |

With more than one MPI process, QuantUI starts pw.x with the `mpirun` in the
same folder as `pw.x`, else the one on `PATH`. The tab's process count starts
at the CPUs your session may use (`SLURM_CPUS_PER_TASK`, then the CPU
affinity), or 1 when there is no `mpirun`.

### Apptainer and NCShare

The molecular image `quantui.sif` has no Quantum ESPRESSO. Use
`quantui-qe.sif`, the same image with QE added; on NCShare, pick it when you
start a session. Building it is described in
[`apptainer/README.md`](https://github.com/The-Schultz-Lab/QuantUI/blob/main/apptainer/README.md#quantum-espresso-image).

## In the app

Open the **Crystals** tab (after Calculate):

1. Pick a crystal from the library, or upload a CIF, POSCAR/CONTCAR, XSF,
   extended XYZ or pw.x input file. The unit cell is drawn in 3D.
2. Choose **Band structure + DOS**, **Band structure**, **Density of states** or
   **Energy only**, a k-point quality (Quick, Standard, Fine), spin
   polarization (on for magnetic library crystals) and MPI processes.
3. Press **Run**. The pw.x log streams below; **Stop** ends the run.

The results show the energy, Fermi level and band gap with the band structure
and DOS plot. Each run is saved under `results/crystals/` (inputs, outputs,
XML and `result.json`; the large wavefunction files are deleted) and can be
reopened from **Previous runs**. Crystal runs are not in History yet.

## From Python

```python
from quantui.periodic import build_crystal, load_crystal, run_qe
from quantui.periodic.plots import plot_bands_dos

si = build_crystal("Si")              # or load_crystal("my.cif")
result = run_qe(si, "bands_dos")      # SCF + band path + DOS
print("\n".join(result.summary_lines()))
plot_bands_dos(result).show()
```

```text
Silicon: PBE / SSSP-efficiency, ecutwfc 30 Ry, ecutrho 240 Ry, k-grid 11×11×11
Total energy: -11.41890... Ha (-310.72... eV; -155.36... eV/atom)
Fermi energy: 6.6... eV
Band gap: 0.575 eV (indirect, from the band path)
```

| `calc_type` | Steps |
| --- | --- |
| `single_point` | SCF |
| `band_structure` | SCF, then eigenvalues along the high-symmetry path |
| `dos` | SCF, then a denser non-self-consistent grid for the DOS |
| `bands_dos` | All three |

Every step's `pw.x` input, output and XML stay in the work folder
(`workdir=`, a temporary folder by default) with a `result.json`.

## Settings

| Setting | Default |
| --- | --- |
| Functional | PBE (matches the SSSP PBE pseudopotentials) |
| Pseudopotentials | SSSP 1.1.2 PBE efficiency ([Prandini *et al.*, npj Comput. Mater. 4, 72 (2018)](https://doi.org/10.1038/s41524-018-0127-2)) |
| Cutoffs | SSSP's recommendation for the hardest element present (`ecutwfc=`, `ecutrho=` override) |
| SCF k-grid | Monkhorst–Pack, ≤ 0.20 Å⁻¹ spacing (`kgrid=` or `kspacing=`) |
| DOS k-grid | ≤ 0.10 Å⁻¹ spacing, Gaussian broadening 0.1 eV |
| Occupations | Marzari–Vanderbilt smearing, 0.01 Ry |
| Band path | Setyawan–Curtarolo path for the Bravais lattice (via ASE) |
| Spin | Polarized when the structure has initial magnetic moments (`spin_polarized=`) |

The band gap is found by counting electrons, not from where smearing put the
Fermi level, so an insulator is never mistaken for a metal. Like every GGA,
PBE underestimates gaps: silicon comes out near 0.6 eV against 1.17 eV
measured.

## Crystal library

Si, Ge, diamond, GaAs, NaCl, MgO, LiF, Al, Na, Cu, Ag and ferromagnetic bcc
Fe, as primitive cells at experimental lattice constants
(`quantui.periodic.list_crystals()`). Structure files: CIF, POSCAR/CONTCAR,
XSF, extended XYZ with a lattice, and pw.x input.

## Limits of this preview

Neutral cells, PBE only, no geometry or cell relaxation, no projected DOS,
no spin–orbit coupling; crystal runs are not in History, Compare or batch
jobs yet.
