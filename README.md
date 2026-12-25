# QuantUI

[![PyPI](https://img.shields.io/pypi/v/quantui?v=2)](https://pypi.org/project/quantui/)
[![CI](https://github.com/The-Schultz-Lab/QuantUI/actions/workflows/ci.yml/badge.svg)](https://github.com/The-Schultz-Lab/QuantUI/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-GitHub%20Pages-blue)](https://the-schultz-lab.github.io/QuantUI/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/The-Schultz-Lab/QuantUI/blob/main/LICENSE)
[![Python](https://img.shields.io/badge/python-3.9%20|%203.10%20|%203.11-blue)](https://www.python.org)

A powerful open-source frontend for DFT and post-HF quantum chemistry.
QuantUI puts [PySCF](https://pyscf.org) and a guarded
[PyFock](https://github.com/manassharma07/PyFock) subset behind an interactive Jupyter/Voilà
UI so you can build molecules, run calculations locally, and visualize the
results — no cluster account, no SLURM, no queueing. Optional engines add
[Psi4](https://psicode.org), semiempirical [xTB](https://github.com/tblite/tblite)
and, for crystals, [Quantum ESPRESSO](https://www.quantum-espresso.org).

Developed by the
[Schultz Lab, North Carolina Central University](https://github.com/The-Schultz-Lab)
as an open alternative to closed-source GUI workflows. Equally suitable for
research and classroom use.

---

## Example results

Real output from QuantUI, straight from the app:

<table>
  <tr>
    <td width="50%" align="center" valign="top">
      <img src="https://raw.githubusercontent.com/The-Schultz-Lab/QuantUI/main/docs/images/cisplatin_lumo.png" alt="Cisplatin LUMO isosurface" width="400"><br>
      <b>Cisplatin LUMO</b><br>
      <sub>Molecular-orbital isosurface · B3LYP/LANL2DZ (ECP on Pt &amp; Cl)</sub>
    </td>
    <td width="50%" align="center" valign="top">
      <img src="https://raw.githubusercontent.com/The-Schultz-Lab/QuantUI/main/docs/images/aspartame_orbital_diagram.png" alt="Aspartame orbital energy-level diagram" width="300"><br>
      <b>Aspartame orbital energies</b><br>
      <sub>Occupied/virtual levels · HOMO–LUMO gap 6.09 eV · B3LYP/6-31G*</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center" valign="top">
      <img src="https://raw.githubusercontent.com/The-Schultz-Lab/QuantUI/main/docs/images/benzene_ir_spectrum.png" alt="Benzene IR spectrum" width="400"><br>
      <b>Benzene IR spectrum</b><br>
      <sub>Analytical Hessian · ωB97X-D/6-31G · the four IR-active bands</sub>
    </td>
    <td width="50%" align="center" valign="top">
      <img src="https://raw.githubusercontent.com/The-Schultz-Lab/QuantUI/main/docs/images/cisplatin_optimization.png" alt="Cisplatin geometry-optimization energy convergence" width="400"><br>
      <b>Geometry optimization</b><br>
      <sub>Cisplatin relaxing over 21 BFGS steps · B3LYP/LANL2DZ</sub>
    </td>
  </tr>
</table>

▶ **[Live interactive gallery →](https://the-schultz-lab.github.io/QuantUI/#examples)** — rotate the 3D structures, and watch the optimization trajectory and a vibrational mode animate.

---

## What it does

- **Molecule input** — paste XYZ coordinates, browse an indexed bundled library
  (organic presets + curated molecules + ~1,900 QM9 structures + **14
  ready-to-run coordination complexes**, searchable by name/formula), or run a
  structure search by name, SMILES, InChI, PubChem CID, InChIKey, or CAS number
  (PubChem → NCI CACTUS → offline bundled-library fallback; SMILES/InChI resolve
  locally with no network), or upload a structure file (XYZ, MOL/SDF, MOL2,
  PDB, CIF, Gaussian input or output)
- **Structure editing** — set a bond length, angle or dihedral to a value,
  delete atoms, add a hydrogen, change an element, undo; pick atoms by
  clicking the viewer. Freeze atoms for a constrained geometry optimization
- **Offline-first** — runs with no internet: the bundled molecule library and
  the 3D viewer's JavaScript (3Dmol.js) are vendored, so structure lookup and
  every 3D view work in an air-gapped classroom. (Network is used only for the
  optional live PubChem/CACTUS search.)
- **3D visualization** — interactive py3Dmol viewer (py3Dmol-first; optional
  plotlymol3d fallback for non-trajectory tasks). A capability-aware backend
  router picks the right renderer per task, and a System Settings toggle persists
  your default-backend preference between sessions
- **In-session calculations** — RHF, UHF, 9 DFT functionals, MP2, CCSD,
  CCSD(T), NMR shielding, TD-DFT UV-Vis, 1D PES scans, Marcus reorganization
  energies, **transition-state searches** (Sella, with an automatic
  frequency check that says whether it found a TS; the starting guess can be
  built from a reactant and a product along an IDPP path) and **IRC reaction paths**
  via PySCF, running in your Python kernel. Optional PyFock (≥0.1.7) adds native-Windows PBE
  single points and geometry optimizations for neutral, closed-shell molecules
  with def2-SVP/def2-TZVP, including orbital and population analysis;
  engine capabilities automatically gate the setup menus
- **More engines (optional)** — pick one under **System Settings → Quantum
  engine**; Automatic never picks them. **Psi4** runs Single Point, Geometry
  Opt and Frequency with HF, the DFT functionals, MP2, CCSD and CCSD(T), with
  conventions matched to PySCF. **xTB** (GFN2-xTB and GFN1-xTB through
  `tblite`) runs the same three calculation types for elements up to radon in
  seconds. Results fill the same cards and panels. Solvent, GPU, checkpoints
  and SLURM batch stay PySCF-only; the setup menus show what the chosen
  engine supports
- **Crystals (preview)** — a **Crystals** tab runs periodic plane-wave PBE
  with Quantum ESPRESSO (`pw.x`): SCF energy, band structure along the
  standard high-symmetry path, density of states and the band gap, for a
  12-crystal teaching library or an uploaded CIF, POSCAR, XSF or pw.x input.
  Crystal runs appear in History, Analysis and Compare, and can be submitted
  to SLURM. See [docs/periodic.md](https://github.com/The-Schultz-Lab/QuantUI/blob/main/docs/periodic.md)
- **Implicit solvent** — PCM solvation (Water, Ethanol, THF, DMSO,
  Acetonitrile) via a single checkbox: single points, solvated geometry
  optimizations, transition-state searches and IRC paths, frequencies (PCM
  Hessian + IR; Raman is not computed in solvent), TD-DFT (non-equilibrium
  excitations) and reorganization energies (gas-phase optimizations, solvated
  single points). NMR and PES scans are gas-phase only
- **Rich results** — total energy, HOMO-LUMO gap, Mulliken and NPA charges,
  Mayer and Wiberg bond orders, dipole
  moment, point group, ⟨S²⟩ with a spin-contamination flag for open-shell
  results, thermochemistry (U, H, S, G, Cv, Cp at any temperature and
  pressure), IR and Raman spectrum charts (stick and Lorentzian-broadened;
  Raman in the gas phase), UV-Vis and ECD spectra, ¹H/¹³C NMR
  chemical shifts, an orbital energy-level diagram with symmetry labels
  (1a₁, 1b₂ …), and a side-by-side comparison table for multiple calculations
- **Surfaces** — any molecular orbital (α and β for unrestricted results), an
  **orbital gallery** of the orbitals around the HOMO–LUMO gap in small linked
  viewers, the electron density, the spin density, and the electrostatic
  potential mapped on the density surface
- **Geometry optimization** — BFGS optimizer with step-by-step trajectory
  animation; vibrational frequency analysis with animated normal modes,
  displacement arrows, an amplitude slider and a table of every mode,
  user-tunable playback FPS, and a per-result-directory disk cache so mode
  switches on repeat visits and history replay are instant
- **Inorganic / coordination complexes** — first-class support for
  transition-metal chemistry the organic pipeline can't handle: 14 bundled
  metal complexes (octahedral / tetrahedral / square-planar / sandwich; aqua,
  ammine, cyanide, carbonyl, halide, oxo, cyclopentadienyl) with correct charge
  and spin; a pre-run guard that catches a metal on an incompatible basis
  (suggests def2-SVP or def2-TZVP, with a one-click switch to def2-SVP;
  LANL2DZ is also available)
  and an impossible charge/multiplicity before the calculation starts; a
  **spin-state helper** that suggests a multiplicity from a metal centre's
  oxidation state and geometry (both high- and low-spin where the ligand field
  decides — you pick); optional **GFN-FF (xtb) pre-optimization** that relaxes a
  metal complex the classical organic force field can't; a warning when a name
  search returns a disconnected salt instead of the coordinated complex; and a
  viewer that draws the coordination bonds so the metal is never a lone dot
- **Results persistence** — every calculation is saved automatically to a
  timestamped directory; a built-in browser lets you reload past results
  after a kernel restart; the full `pyscf.log` is shown inline
- **Move results between computers** — export results as a zip on a
  cluster and import it locally, or pull only the missing results over your
  own SSH key (**History → Move results between computers**; `quantui
  export`, `quantui pull`). Merging never overwrites a result you already have
- **Structure exports** — download XYZ, MOL, or PDB files alongside the
  saved results; script export for a standalone `.py` file. Every export also
  downloads straight to your computer, including from a remote
  Voilà/OnDemand session
- **Plot export** — save IR, Raman, UV-Vis, NMR, PES and orbital plots as
  standalone HTML or PNG
- **Optional GPU acceleration** — when [gpu4pyscf](https://github.com/pyscf/gpu4pyscf)
  and a CUDA-capable NVIDIA GPU are present, single-point SCF calculations auto-offload
  via `mf.to_gpu()` (RHF / UHF / RKS / UKS; post-HF methods and TD-DFT stay on
  CPU). The System Settings tab and every result card show which compute
  device was used. Set `QUANTUI_DISABLE_GPU=1` (or untick **Use GPU when
  available**) to force CPU even when the GPU is available.
  Geometry-optimization SCF and gradient steps offload the same way, as do a
  frequency calculation's reference SCF, analytical Hessian and displaced IR
  SCFs.
- **Cluster batch jobs** — `quantui-batch` submits QuantUI calculations to
  SLURM from a login node over SSH, without starting the image there (presets,
  chaining from another job's optimized geometry, reruns with more memory or
  time, results summaries); `quantui submit` does the same wherever QuantUI is
  installed. See [apptainer/slurm/README.md](https://github.com/The-Schultz-Lab/QuantUI/blob/main/apptainer/slurm/README.md)
- **Timing calibration** — one-click benchmark suite populates the time
  estimator with real machine data so predictions are accurate from the first run
- **Voilà app mode** — serve the notebook as a polished widget-only UI (no
  code visible), with seven colour themes (Warm, the default; Bright, Dark,
  Midnight, Dark Blue, Hot Pink, Dark Maroon), a dedicated output log, and an
  in-app bug-report form

---

## Platform requirements

| Platform | Works? | Notes |
| --- | --- | --- |
| Linux / macOS | Full | PySCF installs natively |
| WSL (Windows) | Full | Use an Ubuntu WSL environment |
| Windows (native) | Partial | PyFock runs guarded PBE single points and geometry optimizations; use WSL/Apptainer for the full PySCF feature set |

### Windows users: native PyFock or the full container

For native Windows, install the PyFock subset:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install "quantui[pyfock,ase,app]"
```

In **System Settings → Quantum engine**, select PyFock (or leave Automatic
selected when PySCF is absent). The validated subset supports neutral,
closed-shell PBE single points and geometry optimizations with def2-SVP or
def2-TZVP. Density fitting is always enabled, analytical gradients drive
optimization, and orbital, Mulliken, dipole, and cube analysis are retained.
Hybrids, charged/open-shell systems, solvent, and checkpoint warm starts remain
PySCF-only. Optional PyFock GPU acceleration is available separately through
CuPy; geometry optimization uses numerical forces on GPU because PyFock 0.1.7
does not yet provide analytical GPU gradients.

PySCF does not install on Windows natively. For the complete feature set, the
[`apptainer/quantui.def`](https://github.com/The-Schultz-Lab/QuantUI/blob/main/apptainer/quantui.def) container bundles
the complete environment and runs anywhere Apptainer/Singularity is available.
See [`apptainer/README.md`](https://github.com/The-Schultz-Lab/QuantUI/blob/main/apptainer/README.md) for build and run instructions.

---

## Installation

### Option A — conda (recommended for Linux/macOS/WSL)

```bash
# Get the source
git clone https://github.com/The-Schultz-Lab/QuantUI.git
cd QuantUI

# Create a dedicated environment
conda create -n quantui python=3.11
conda activate quantui

# Install with PySCF and ASE
pip install -e ".[pyscf,ase,app]"
```

### Option B — pip only

```bash
python -m pip install "quantui[pyscf,ase,app]"
quantui run app --open     # the PyPI package does not include the notebooks
```

For the limited native-Windows engine instead:

```bash
python -m pip install "quantui[pyfock,ase,app]"
```

### Option C — Apptainer container (Windows / reproducible deployment)

See [apptainer/README.md](https://github.com/The-Schultz-Lab/QuantUI/blob/main/apptainer/README.md).

### Optional: GPU acceleration (NVIDIA + Linux / WSL)

If you have an NVIDIA GPU, QuantUI can offload SCF calculations to it
through [gpu4pyscf](https://github.com/pyscf/gpu4pyscf). This is **fully
optional** — without these packages QuantUI runs on CPU exactly as
before, and you can re-disable GPU at any time with
`export QUANTUI_DISABLE_GPU=1`.

**Step 1 — check your CUDA driver version:**

```bash
nvidia-smi   # "CUDA Version: 13.x" or "CUDA Version: 12.x" in the top-right
```

> The `CUDA Version` field reports your **driver's** maximum supported
> runtime. You do **not** need to install the CUDA Toolkit — the wheels
> below bundle their own runtime libraries.

**Step 2 — install the CUDA-suffixed wheels matching your driver:**

```bash
# CUDA 13.x driver
pip install gpu4pyscf-cuda13x cupy-cuda13x cutensor-cu13

# CUDA 12.x driver
pip install gpu4pyscf-cuda12x cupy-cuda12x cutensor-cu12
```

> ⚠ **Do not** `pip install gpu4pyscf` or `pip install cupy` (without a
> CUDA suffix). Those are source distributions that try to compile
> against your local CUDA toolkit and will fail with
> `FileNotFoundError: 'nvcc'` on any machine without the full toolkit
> installed. The CUDA-suffixed wheels (`-cuda12x`, `-cuda13x`) are
> prebuilt binaries — no `nvcc`, no compilation, no toolkit required.

**Step 3 — verify the install:**

```bash
python -c "import gpu4pyscf, cupy; print('GPUs:', cupy.cuda.runtime.getDeviceCount())"
```

Should print `GPUs: 1` (or more). Once verified, launch QuantUI as usual
— the System Settings tab's **GPU offload (gpu4pyscf)** row shows ✓ and
the device name, and result cards display the compute device.

**Method coverage** (per the gpu4pyscf docs):

| Method | GPU offload |
| --- | --- |
| RHF, UHF, RKS, UKS (any DFT functional): single points, optimizations, frequencies | Yes |
| TD-DFT | CPU (QuantUI does not offload the excited-state step) |
| MP2, CCSD, CCSD(T) | CPU only (QuantUI skips GPU offload for post-HF methods) |

Whenever gpu4pyscf can't offload a particular call, QuantUI falls back
to CPU automatically and the result card reflects which device ran.

### Optional: PyFock GPU acceleration

PyFock uses its own CuPy/Numba CUDA implementation; it does not use
`gpu4pyscf`. Install the PyFock engine and the CUDA-suffixed CuPy extra that
matches the NVIDIA driver reported by `nvidia-smi`:

```bash
# CUDA 13.x driver
pip install "quantui[pyfock,pyfock-gpu-cuda13x]"

# CUDA 12.x driver
pip install "quantui[pyfock,pyfock-gpu-cuda12x]"
```

PyFock GPU use is guarded independently: QuantUI requires CuPy to import and
report a CUDA device, and still honors the Settings GPU toggle and
`QUANTUI_DISABLE_GPU=1`. If the probe fails, PyFock falls back to CPU and
reports the reason. GPU single points use PyFock's GPU SCF/integral/XC path;
GPU geometry optimizations use numerical finite-difference forces because the
installed PyFock release's analytical gradient implementation is CPU-only.

### Optional: transition-state searches (Sella)

The **Transition State** calc type uses [Sella](https://github.com/zadorlab/sella),
installed as an optional extra:

```bash
pip install "quantui[ts]"
```

Sella pulls in jax/jaxlib (about 380 MB) and is LGPL-3.0, used as a
separately installed library. Without it the calc type stays in the menu and
says how to install it. It also runs as a SLURM batch job
(`quantui-batch submit FILE --calc transition_state`); both Apptainer images
include it.

### Optional: GFN-FF metal pre-optimization (xtb)

The classical (MMFF/UFF) pre-optimizer relies on RDKit's organic valence
model, which can't handle a transition metal. Install
[xtb](https://github.com/grimme-lab/xtb) to enable **GFN-FF**, a general
force field that relaxes coordination complexes across the whole periodic
table. Fully optional — without it, metal pre-opt simply reports that it
isn't available and points you to the DFT geometry optimization.

```bash
# Linux (PyPI wheels bundle the compiled library):
pip install "quantui[xtb]"

# Windows / macOS (no PyPI wheel — use conda-forge):
conda install -c conda-forge xtb-python
```

QuantUI detects xtb automatically and routes metal pre-optimizations through
GFN-FF; organic molecules still use the faster RDKit force field.

### Optional: more engines (xTB, Psi4, Quantum ESPRESSO)

Each is detected when present and offered in the app; nothing changes for a
PySCF-only install.

```bash
# xTB engine (GFN2-xTB / GFN1-xTB) — pip wheels for Linux and macOS
pip install "quantui[tblite]"            # or: conda install -c conda-forge tblite-python

# Psi4 engine — conda-forge only (the 1.11 floor keeps numpy and PySCF on OpenBLAS)
conda install -c conda-forge "psi4>=1.11" dftd3-python

# Quantum ESPRESSO for the Crystals tab, with the SSSP pseudopotentials
conda install -c conda-forge qe sssp
```

`local-setup/environment.yml` and the `quantui.sif` image already include
xTB and Psi4. Quantum ESPRESSO has its own image, `quantui-qe.sif`, built on
top of `quantui.sif` — see
[apptainer/README.md](https://github.com/The-Schultz-Lab/QuantUI/blob/main/apptainer/README.md).

---

## Quick start

```bash
# Any install (including pip from PyPI): start the Voilà app
quantui run app --open

# From a source checkout (Option A), you can also open the notebook directly.
conda activate quantui

# JupyterLab (full IDE — shows code)
jupyter lab notebooks/molecule_computations.ipynb

# Voilà app mode (widget-only UI — code hidden)
voila notebooks/molecule_computations.ipynb
```

Open the notebook, pick a molecule, choose a method and basis set, and click
**Run Calculation**. Results appear directly in the notebook.

---

## Launching QuantUI as an app

For the smoothest day-to-day experience, QuantUI ships three double-clickable
launchers that activate the right conda environment, install the editable
package on first run (and only re-install when `pyproject.toml` actually
changes), clear any stale bytecode, start Voilà on port `8867`, and open the
app in your default browser. Edits to `quantui/*.py` are picked up live with
no rebuild.

| Platform | File | Action |
| --- | --- | --- |
| Windows | [`launchers/launch-native.bat`](https://github.com/The-Schultz-Lab/QuantUI/blob/main/launchers/launch-native.bat) | Activates the `quantui` conda env inside WSL Ubuntu, runs Voilà, and opens `http://localhost:8867/?token=…` (a new login token each launch) |
| macOS | [`launchers/launch-native.command`](https://github.com/The-Schultz-Lab/QuantUI/blob/main/launchers/launch-native.command) | Activates the local `quantui` conda env directly (no WSL needed) and does the same |
| Linux / WSL | [`launchers/launch-native.sh`](https://github.com/The-Schultz-Lab/QuantUI/blob/main/launchers/launch-native.sh) | Run `./launchers/launch-native.sh` from a Linux or WSL terminal; activates `quantui` and does the same |

All launchers reuse port `8867` and open the app with a fresh per-launch login
token, so other users on the machine cannot reach your session. They **auto-detect your conda installation** — miniforge
(recommended), miniconda, or anaconda, in your home directory or a system
prefix — so no path editing is needed regardless of which you installed.

> **WSL users — clone into the Linux filesystem, not `/mnt/c`.** Running
> `pip install -e .` (or the launchers) against a repo on the Windows drive
> (`/mnt/c/...`) fails with `error: [Errno 1] Operation not permitted` because
> the 9P bridge WSL uses for Windows files doesn't support the file operations
> an editable build needs — and it's ~10× slower besides. Clone the repo into
> your WSL home instead and work from there:
>
> ```bash
> git clone https://github.com/The-Schultz-Lab/QuantUI.git ~/GitHub/QuantUI
> cd ~/GitHub/QuantUI
> ```
>
> Then open it in VS Code with `code .` (installs the WSL server and reopens
> the window connected to WSL). `launchers/launch-native.sh` resolves its own
> location, so it works from any clone path.

### Windows — pin to the Start menu

1. Right-click [`launchers/launch-native.bat`](https://github.com/The-Schultz-Lab/QuantUI/blob/main/launchers/launch-native.bat) in
   File Explorer → **Send to** → **Desktop (create shortcut)**.
2. Rename the shortcut to something friendly like `QuantUI`.
3. *(Optional)* Right-click the shortcut → **Properties** → **Change Icon...**
   and point at `docs\logo.ico` for a proper app icon.
4. Move the shortcut into your Start-menu folder so it appears with normal
   apps. Either:
   - press `Win+R`, paste
     `%APPDATA%\Microsoft\Windows\Start Menu\Programs`, and drop the
     shortcut there *(per-user — recommended)*; or
   - paste `%ProgramData%\Microsoft\Windows\Start Menu\Programs` for an
     all-users install.
5. Open the Start menu, find **QuantUI**, right-click it, and choose
   **Pin to Start** (or **Pin to taskbar**).

You now launch QuantUI like any other Windows app — one click and Voilà opens
in your browser.

### macOS — pin to the Dock / Launchpad

**Quickest:** double-click
[`launchers/launch-native.command`](https://github.com/The-Schultz-Lab/QuantUI/blob/main/launchers/launch-native.command)
from Finder. macOS will open Terminal, run the script, and pop the app open
in your browser. The first launch is gated by Gatekeeper: right-click the
file → **Open** → **Open** to clear it (one time only).

**App-like experience (recommended):** wrap the launcher in a tiny Automator
application so it lives in Launchpad and pins to the Dock.

1. Open **Automator** (Spotlight → "Automator") → **New Document** →
   **Application**.
2. In the actions library on the left, find **Run Shell Script** and drag it
   into the workflow pane on the right.
3. Set **Shell** to `/bin/bash` and **Pass input** to **as arguments**, then
   replace the script body with the single line below (adjust the path if
   your clone lives elsewhere):

   ```bash
   "$HOME/path/to/QuantUI/launchers/launch-native.command"
   ```

4. **File → Save** → name it `QuantUI` → save into `/Applications`.
5. *(Optional)* Set a custom icon: in Finder, open `docs/logo.svg` in
   **Preview**, **Edit → Select All → Copy**, then in Finder select the
   new `QuantUI.app`, **File → Get Info**, click the small icon in the
   top-left of the Info window, and **Edit → Paste**.
6. Open Launchpad, find **QuantUI**, drag it into the Dock to pin it.

You now have a real `.app` you can launch from Spotlight, Launchpad, or the
Dock — it just runs the `.command` script under the hood, so any
`quantui/*.py` edits take effect immediately on the next launch.

> **Linux users:** the same `launchers/launch-native.command` script works from
> a terminal — `./launchers/launch-native.command`. To wire it into your desktop
> environment as a pinned app, create a `.desktop` entry pointing at the
> script.

---

## Command-line toolkit

QuantUI ships a small CLI for inspecting state and generating reports
from outside the notebook — useful for verifying GPU offload before a
long run, tailing the event log, and building a usage / speedup
dashboard. After installation:

```bash
quantui log tail -n 50        # last 50 events from event_log.jsonl
quantui gpu check             # is GPU offload available right now?
quantui analytics build --open  # build dashboard.html + open in browser
quantui submit water.xyz --calc frequency --method B3LYP --basis def2-SVP  # SLURM batch job
quantui export                # zip saved results (with a manifest) to move them
quantui pull zip results.zip  # merge a results zip into your History
quantui pull ncshare          # fetch only the missing results over SSH
```

On a cluster, `apptainer exec IMAGE quantui install-launcher DIR` writes the
`quantui-batch` launcher for submitting from a login node — see
[apptainer/slurm/README.md](https://github.com/The-Schultz-Lab/QuantUI/blob/main/apptainer/slurm/README.md).

Full reference with all flags and examples: [docs/CLI.md](https://github.com/The-Schultz-Lab/QuantUI/blob/main/docs/CLI.md).

---

## Using QuantUI results in other tools

QuantUI's M-EXPORT milestone writes portable companion files alongside
every result so you can hand-off to Avogadro, IQmol, Jmol, VMD, ASE-GUI,
or any spreadsheet without screen-scraping. The quick reference:

| Goal | QuantUI file | Tool |
| --- | --- | --- |
| MOs in 3D, vibrations | `result.molden` | Avogadro 2, IQmol, Jmol |
| Geometry-opt / PES replay | `trajectory.xyz` or `.traj` | VMD, Avogadro, ASE-GUI |
| Orbital isosurface | `isosurfaces/<orb>.cube` | Avogadro, VMD, ChimeraX |
| Spectrum data in Excel | `*_data_*.csv` | Excel, LibreOffice, pandas |
| Share whole result | `<result>.zip` (Export bundle) | Any unzip tool |

Full per-tool walkthrough with troubleshooting: [docs/IMPORTING-INTO-AVOGADRO.md](https://github.com/The-Schultz-Lab/QuantUI/blob/main/docs/IMPORTING-INTO-AVOGADRO.md).

---

## Tutorials

Six step-by-step notebooks in [`notebooks/tutorials/`](https://github.com/The-Schultz-Lab/QuantUI/tree/main/notebooks/tutorials/):

| Notebook | Topic |
| --- | --- |
| [01_first_calculation.ipynb](https://github.com/The-Schultz-Lab/QuantUI/blob/main/notebooks/tutorials/01_first_calculation.ipynb) | Your first RHF calculation |
| [02_basis_set_study.ipynb](https://github.com/The-Schultz-Lab/QuantUI/blob/main/notebooks/tutorials/02_basis_set_study.ipynb) | Comparing STO-3G, 6-31G, 6-31G*, cc-pVDZ |
| [03_multiplicity_radicals.ipynb](https://github.com/The-Schultz-Lab/QuantUI/blob/main/notebooks/tutorials/03_multiplicity_radicals.ipynb) | Open-shell molecules and UHF |
| [04_charged_species.ipynb](https://github.com/The-Schultz-Lab/QuantUI/blob/main/notebooks/tutorials/04_charged_species.ipynb) | Ions and charged systems |
| [05_comparing_results.ipynb](https://github.com/The-Schultz-Lab/QuantUI/blob/main/notebooks/tutorials/05_comparing_results.ipynb) | Side-by-side result analysis |
| [06_crystals_band_structures.ipynb](https://github.com/The-Schultz-Lab/QuantUI/blob/main/notebooks/tutorials/06_crystals_band_structures.ipynb) | Crystals: band structures, DOS, band gaps (Quantum ESPRESSO) |

The notebooks are not in the PyPI package; clone the repository to run them.

---

## Supported calculations

### Methods

| Method | Type | Best for |
| --- | --- | --- |
| RHF | Hartree-Fock | Closed-shell molecules; baseline reference |
| UHF | Hartree-Fock | Radicals and open-shell systems |
| B3LYP | DFT hybrid | General organic chemistry (default DFT choice) |
| PBE | DFT GGA | Large molecules; metals; when speed matters |
| PBE0 | DFT hybrid | Charge-transfer, band gaps |
| M06-2X | DFT meta-hybrid | Thermochemistry, barrier heights |
| wB97X-D3(BJ) | DFT range-sep. + D3(BJ) dispersion | Non-covalent interactions, excited states |
| CAM-B3LYP | DFT range-sep. | Charge-transfer UV-Vis, Rydberg states |
| M06-L | DFT local meta-GGA | Large molecules; transition metals |
| HSE06 | DFT screened hybrid | Band gaps, large molecules |
| PBE-D3 | DFT GGA + Grimme D3 (zero damping) | Van der Waals complexes, stacking |
| MP2 | Post-HF | Accurate energetics for small molecules (O(N⁵)) |
| CCSD | Post-HF coupled cluster | High-accuracy small-molecule energies (O(N⁶)) |
| CCSD(T) | Post-HF coupled cluster | Benchmark "gold standard" energies (O(N⁷); CPU only) |

### Calculation types

| Type | Output |
| --- | --- |
| Single Point | Energy, HOMO-LUMO gap, Mulliken and NPA charges, Mayer/Wiberg bond orders, dipole moment |
| Geometry Opt | Optimised structure, trajectory animation; optional frozen atoms |
| Transition State | Saddle point near the input geometry, or from a reactant + product guess path (Sella, optional `[ts]` extra), then a frequency check: transition state, minimum, or higher-order saddle point; animated imaginary mode |
| IRC | Reaction path from a Transition State result, downhill both ways to the minima it connects (Sella); barrier from each side, energy profile and animated path |
| Frequency | Vibrational frequencies, ZPVE, IR intensities, thermochemistry at any temperature and pressure, animated normal modes, IR spectrum chart (stick / Lorentzian broadened) |
| UV-Vis (TD-DFT) | Excitation energies, oscillator strengths, UV-Vis spectrum plot; rotatory strengths and ECD spectrum |
| NMR Shielding | ¹H and ¹³C chemical shifts relative to TMS via GIAO (TMS reference shieldings computed by QuantUI at common levels; other levels fall back to B3LYP/6-31G\* and say so); closed-shell HF/DFT only, not meta-GGAs (M06-2X, M06-L); tabulated by element |
| PES Scan | 1D potential energy surface along a bond, angle, or dihedral; energy profile chart; geometry animation at each scan point |
| Reorganization Energy | Marcus four-point internal reorganization energy λ = λ₁ + λ₂ for hole (cation) and/or electron (anion) transfer |

### Basis sets

STO-3G (fast, good for learning) → 3-21G → 6-31G / 6-31G\* / 6-31G\*\* / 6-311G\*\* →
cc-pVDZ / cc-pVTZ → def2-SVP / def2-TZVP → LANL2DZ

**Diffuse** sets for anions (including radical anions) and weakly bound species:
6-31+G\* / 6-31++G\*\* / aug-cc-pVDZ / def2-SVPD.

For **transition metals and heavy elements**, use **def2-SVP** / **def2-TZVP**
or **LANL2DZ** — these carry the effective core potentials that cover metals,
whereas the Pople (`6-31G…`) and Dunning (`cc-pV…`) sets do not. QuantUI's
pre-run guard flags a metal on an incompatible basis and offers a one-click
switch to def2-SVP before the calculation starts.

---

## Running tests

```bash
# Same extras as CI. With only ".[dev]" there is no PySCF/ASE/xtb/Sella, and
# the numerical suite skips silently instead of running.
pip install -e ".[pyscf,ase,dev,xtb,ts]"

# All tests (Linux/macOS — needs the extras above)
pytest -m "not network"

# Skip PySCF-dependent tests (Windows without container)
pytest -m "not network" \
  --ignore=tests/test_session_calc.py \
  --ignore=tests/test_optimizer.py \
  --ignore=tests/test_preopt.py
```

---

## Project structure

```text
quantui/                  Main package
  app.py                  QuantUIApp — widget orchestration, run dispatch, panel registry
  app_analysis.py         Analysis-tab _pop_* methods + panel switcher
  app_builders.py         _build_* widget construction
  app_runflow.py          _do_run + run/orchestration UI handlers
  app_visualization.py    Trajectory / vib / IR / orbital / PES rendering
  app_history.py          History tab loaders, replay context
  app_formatters.py       Result-card and text formatters
  app_exports.py          Export handlers (XYZ/MOL/PDB/script)
  app_viewer.py           Read-only History + Analysis viewer (`quantui view`)
  cli.py                  `quantui` command-line toolkit
  engines/                Engine seam: PySCF, PyFock, Psi4, xTB, Quantum ESPRESSO
  periodic/               Crystals: pw.x inputs, k-paths, band structure, DOS
  results_merge.py        Merge results from a zip or another folder
  ncshare_pull.py         Pull missing results from NCShare over SSH
  molecule.py             Molecule input and validation
  session_calc.py         In-session PySCF runner (RHF/UHF/DFT/MP2/PCM)
  freq_calc.py            Vibrational frequency + thermochemistry
  ir_plot.py              IR spectrum chart (stick / Lorentzian broadened)
  raman_calc.py           Static Raman activities (gas phase)
  raman_plot.py           Raman spectrum chart
  tddft_calc.py           TD-DFT UV-Vis excited-state calculations
  ts_search.py            Transition-state search (Sella) + frequency check
  irc.py                  IRC reaction path from a transition state (Sella)
  reorganization_energy.py  Marcus four-point reorganization energy
  nmr_calc.py             NMR shielding + ¹H/¹³C chemical shifts
  pes_scan.py             1D potential energy surface scan
  optimizer.py            QM geometry optimization with trajectory
  visualization_py3dmol.py  3D viewer (py3Dmol-first; plotlymol fallback)
  viz_backend_router.py   Capability-aware backend router (pure function)
  viz_assets.py           Offline-safe 3Dmol.js loading (vendored, no CDN)
  user_settings.py        Persistent user preferences (~/.quantui/settings.json)
  vib_cache.py            On-disk cache of rendered vib-mode HTML
  orbital_visualization.py  Orbital energy diagrams + cube-file viewer
  pubchem.py              Structure search client (PubChem + RDKit)
  cactus.py               NCI CACTUS resolver (fallback structure source)
  structure_providers.py  Unified resolver chain with offline fallback
  molecule_library.py     Indexed 3-tier bundled molecule library
  comparison.py           Side-by-side result tables
  results_storage.py      Timestamped result persistence (schema v2)
  calc_log.py             Performance + event logging, time estimation
  issue_tracker.py        In-app bug-report DB
  benchmarks.py           Timing calibration benchmark suite
  config.py               Methods, basis sets, solvent/NMR options, presets
  ase_bridge.py           ASE structure I/O
  batch_launcher.py       Renders the quantui-batch login-node launcher
  backends/               SLURM batch backend, worker and job registry
  preopt.py               RDKit MMFF94/UFF (+ optional xtb GFN-FF) pre-optimization
  data/                   Bundled library (SQLite + manifests) + vendored 3Dmol.js
notebooks/
  molecule_computations.ipynb   Main user-facing interface (3-cell launcher)
  tutorials/                    Step-by-step guided notebooks (01–06)
tests/                    pytest test suite (~6,900 tests; run in parallel via pytest-xdist)
apptainer/                Container definition for reproducible deployment
local-setup/              Conda environment definition
pyproject.toml            Package metadata and tool config
CHANGELOG.md              Release history (Keep a Changelog format)
```

---

## License

[MIT](https://github.com/The-Schultz-Lab/QuantUI/blob/main/LICENSE) — Copyright 2026 The Schultz Lab, North Carolina Central University
