# QuantUI Viewer — lightweight History + Analysis

A cut-down QuantUI for browsing results on any laptop: only the **History** and
**Analysis** tabs, pointed at a results folder. No quantum engine (PySCF) is
installed, so nothing here can run a calculation.

It is the normal app in viewer mode — `QuantUIApp(viewer=True)` — so every
panel is the same code as the full app. From a dev install:

```bash
quantui view path/to/results     # or just `quantui view` and pick the folder in the app
```

Two ways to ship it, both built by
[`.github/workflows/viewer-builds.yml`](../../.github/workflows/viewer-builds.yml).
Where students get them:

- **Browser build** — published with the docs by
  [`pages.yml`](../../.github/workflows/pages.yml) at
  `https://the-schultz-lab.github.io/QuantUI/viewer/app/voici/render/viewer.html`
  (CDN Pyodide), linked from the docs page
  [`docs/viewer.md`](../../docs/viewer.md) (`/viewer/`). Rebuilt on every
  release and on docs / `packaging/viewer/` changes to `main`.
- **Installers** — attached to each GitHub Release by `viewer-builds.yml`
  when the release is published.

| | Desktop installer (`installer/`) | Browser build (`browser/`) |
| --- | --- | --- |
| User gets | `.exe` / `.pkg` / `.sh` plus a "QuantUI Viewer" shortcut | A web page, nothing installed |
| Results folder | Any folder on disk (type the path, **Open**) | Upload a `.zip` of it (**Upload .zip**) |
| Offline | Yes | Only if Pyodide is self-hosted (see below) |
| Size | Installer download Windows 144, macOS 125, Linux 160 MB; ~600 MB installed (CI build 2026-12-24; v0.15.1 was 203 / 176 / 216 MB) | ~45 MB first load; 46 MB site with CDN Pyodide, 76 MB self-hosted (pruned) |
| Isosurfaces | HOMO/LUMO saved with the result (QuantUI 0.11.0+); others need PySCF | Same as the installer |
| Signing | **Unsigned** — see below | None needed |

## Desktop installer

[conda constructor](https://github.com/conda/constructor) bundles Python,
Voilà and the viewer's conda-forge dependencies; `post_install.*` installs the
QuantUI wheel and creates the shortcut (Desktop + Start menu on Windows,
`~/Applications/QuantUI Viewer.app` on macOS, a `.desktop` entry on Linux). The
shortcut runs `quantui view`, which starts Voilà on a free `127.0.0.1` port and
opens the browser. **Exit** in the app stops it.

The installers are **not code-signed**. First run:

- **Windows** — SmartScreen shows "Windows protected your PC": click
  **More info → Run anyway**. Choose "Just Me" (no admin rights needed).
- **macOS 15+** — the `.pkg` is blocked the first time. Open **System Settings →
  Privacy & Security**, scroll to the message about the installer, click
  **Open Anyway**, and enter your password. Needs an admin account. The app the
  installer creates is made on your Mac, not downloaded, so it should open
  without a further prompt (not yet confirmed on a real Mac).
- **Linux** — `bash QuantUI-Viewer-*.sh` (needs a terminal once).

Each release also carries `SHA256SUMS.txt` for the installers; check a
download with `sha256sum -c SHA256SUMS.txt --ignore-missing` (Linux),
`shasum -a 256 -c SHA256SUMS.txt --ignore-missing` (macOS) or
`Get-FileHash` (Windows).

Free signing for the Windows installer is available to open-source projects
through the [SignPath Foundation](https://signpath.org/); macOS notarization has
no free route.

## Browser build

[Voici](https://github.com/voila-dashboards/voici) turns the viewer notebook
into a static site whose Python kernel is Pyodide (CPython compiled to
WebAssembly). `build.sh` bundles the QuantUI wheel and its pure-Python
dependencies into the site, so nothing is fetched from PyPI at runtime.

```bash
python packaging/viewer/browser/make_samples.py samples     # demo results (needs PySCF)
packaging/viewer/browser/build.sh dist/quantui-*.whl samples site [pyodide-X.tar.bz2]
python -m http.server -d site 8000    # then open http://localhost:8000/voici/render/viewer.html
```

Serve it over HTTP (GitHub Pages works); `file://` cannot run it. Without a
Pyodide tarball the site loads Pyodide from the jsDelivr CDN; pass the tarball
from the [Pyodide releases](https://github.com/pyodide/pyodide/releases) (the
version `jupyterlite-pyodide-kernel` 0.7.0 expects is 0.29.0) to self-host it,
offline-capable after the first visit. `prune_pyodide.py` then deletes every
Pyodide package outside the dependency closure of what the viewer loads
(`ROOTS` in that file), so the site is ~76 MB instead of ~530 MB. If a new
viewer import needs another Pyodide package, add it to `ROOTS`: a pruned
build fails offline with "The following error occurred while loading X".

What keeps the site small (VW.8):

- `build.sh` copies in only the widgets-manager and Pyodide-kernel lab
  extensions (`--ignore-sys-prefix`). Otherwise every extension in the build
  environment lands in the site and is fetched on each page load: Voici's own
  xeus extension (6 MB), and, in CI, QuantUI's `jupyterlab-plotly` (4.6 MB)
  and Notebook's (which fails to load in Voici anyway).
- No source maps (`--no-sourcemaps`, 43 MB): browsers fetch them only for
  devtools.
- No `widgetsnbextension` wheel: the Pyodide kernel ships its own.
- matplotlib still loads in the browser (~9 MB of the first load): Pyodide's
  IPython depends on `matplotlib-inline`, which depends on matplotlib, so the
  kernel pulls it in whatever the notebook asks for.

Browser differences, all handled in code:

- **No threads.** `Thread.start()` raises in Pyodide, so background renders
  (vibrational animation, isosurface, export) run inline instead
  (`app_visualization._start_daemon`).
- **3D viewer is py3Dmol only.** plotlymol needs RDKit, which Pyodide lacks.
- **No Exit button** (there is no server to stop) and no local disk: results
  arrive as an uploaded `.zip`, unpacked into the page's in-memory filesystem.
  They are gone when the tab closes, and never leave the computer.

Version pins in `build.sh` matter: `jupyterlite-pyodide-kernel` 0.7.2 does not
load under `voici` 0.10.0 (built against a newer JupyterLab); 0.7.0 does.

## Known gaps

- Only the HOMO and LUMO isosurfaces the full app saved with the result
  (`frontier_cubes/`, QuantUI 0.11.0 or later) can be drawn. Other orbitals,
  density and ESP surfaces need PySCF to compute the cube, so neither build
  offers them (the panel says so).
- Thermochemistry is shown as saved with the result; recomputing at another
  T / P needs PySCF. Mode symmetry labels are likewise saved at calc time.
- The **Upload .zip** button shows a file count, e.g. "(0)": ipywidgets'
  `FileUpload` draws it, and it has no option to turn it off.
- Voilà's page template loads Font Awesome icons from a CDN; offline, the
  button icons are missing (labels still show).
