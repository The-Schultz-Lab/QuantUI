#!/usr/bin/env bash
# Build the browser (Voici + Pyodide) QuantUI Viewer as a static site.
#
#   packaging/viewer/browser/build.sh WHEEL SAMPLES_DIR OUT_DIR [PYODIDE_TARBALL]
#
# WHEEL           the quantui-*.whl to bundle
# SAMPLES_DIR     result folders shipped as demo content (may be empty)
# OUT_DIR         where the static site is written (serve it over HTTP; file://
#                 cannot run WebAssembly workers)
# PYODIDE_TARBALL optional pyodide-X.tar.bz2 to self-host (offline-capable).
#                 Pruned to the packages the viewer loads (prune_pyodide.py):
#                 ~31 MB of Pyodide instead of ~415 MB. Omitted: Pyodide loads
#                 from the jsDelivr CDN.
#
# Pins matter: jupyterlite-pyodide-kernel 0.7.2 is built against a newer
# JupyterLab than voici 0.10.0 ships and fails to load ("Shared module
# @jupyterlab/pluginmanager doesn't exist"); 0.7.0 matches. The xeus addon is
# disabled because the kernel is Pyodide, not xeus-python.
#
# Size (VW.8): the site takes only the two lab extensions the viewer needs
# (widgets manager, Pyodide kernel), not every extension in the build
# environment. Voici requires jupyterlite-xeus, and the build env usually has
# QuantUI's own deps (notebook, jupyterlab-plotly), whose extensions were
# copied in and fetched on every page load (xeus 6 MB, plotly 4.6 MB; the
# notebook one failed to load). Source maps are left out too: browsers fetch
# them only when devtools are open.
set -euo pipefail
WHEEL=$1 SAMPLES=$2 OUT=$3 TARBALL=${4:-}
HERE=$(cd "$(dirname "$0")" && pwd)
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT

python -m pip install --quiet "voici==0.10.0" "jupyterlite-pyodide-kernel==0.7.0" \
    "jupyterlab_widgets==3.0.17"
mkdir -p "$WORK/content" "$WORK/wheels"
cp "$HERE/viewer.ipynb" "$WORK/content/"
mkdir -p "$WORK/content/sample_results"
cp -r "$SAMPLES"/. "$WORK/content/sample_results/" 2>/dev/null || true
cp "$WHEEL" "$WORK/wheels/"
# widgetsnbextension is not bundled: the Pyodide kernel ships its own
# placeholder, and the real wheel is 2 MB of classic-notebook JavaScript.
python -m pip download --quiet --no-deps --only-binary=:all: --dest "$WORK/wheels" \
    --python-version 3.13 --platform any \
    plotly narwhals py3Dmol "ipywidgets==8.1.9" comm "jupyterlab_widgets==3.0.17"

LABEXT=$(python -c "import sys; print(sys.prefix)")/share/jupyter/labextensions
ARGS=(--contents content --output-dir "$(realpath -m "$OUT")" --piplite-wheels wheels
      --disable-addons jupyterlite-xeus --no-sourcemaps --ignore-sys-prefix
      --LiteBuildConfig.federated_extensions="$LABEXT/@jupyter-widgets/jupyterlab-manager"
      --LiteBuildConfig.federated_extensions="$LABEXT/@jupyterlite/pyodide-kernel-extension")
if [ -n "$TARBALL" ]; then
    ARGS+=(--PyodideAddon.pyodide_url="$(realpath "$TARBALL")")
fi
(cd "$WORK" && voici build "${ARGS[@]}")
if [ -n "$TARBALL" ]; then
    python "$HERE/prune_pyodide.py" "$OUT/static/pyodide"
fi
echo "Built $(du -sh "$OUT" | cut -f1) site at $OUT — open voici/render/viewer.html"
