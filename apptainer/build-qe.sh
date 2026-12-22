#!/usr/bin/env bash
# build-qe.sh — Build the QuantUI + Quantum ESPRESSO image (quantui-qe.sif)
#
# Usage (run from the repo root, AFTER building quantui.sif):
#   bash apptainer/build-qe.sh            # build to repo root
#   bash apptainer/build-qe.sh --clean    # overwrite an existing quantui-qe.sif
#   bash apptainer/build-qe.sh --test     # build + run the QE image tests
#   bash apptainer/build-qe.sh --fakeroot # build without root (HPC systems)
#
# quantui-qe.sif is a layer on quantui.sif (DEC-040), so rebuild it after
# every quantui.sif rebuild, or it keeps the app code of the old base.
# ──────────────────────────────────────────────────────────────────────────────
set -euo pipefail

DEF="apptainer/quantui-qe.def"
BASE_SIF="quantui.sif"
SIF="quantui-qe.sif"
APPTAINER_CMD="${APPTAINER_CMD:-apptainer}"

CLEAN=false
RUN_TESTS=false
FAKEROOT=false

for arg in "$@"; do
  case "$arg" in
    --clean)    CLEAN=true ;;
    --test)     RUN_TESTS=true ;;
    --fakeroot) FAKEROOT=true ;;
    --help|-h)
      sed -n '2,12p' "$0" | sed 's/^# //'
      exit 0
      ;;
    *)
      echo "Unknown flag: $arg  (use --help)" >&2
      exit 1
      ;;
  esac
done

if ! command -v "$APPTAINER_CMD" &>/dev/null; then
  echo "ERROR: apptainer not found."
  exit 1
fi
if [[ ! -f "$DEF" ]]; then
  echo "ERROR: Definition file not found: $DEF"
  echo "Run this script from the repo root (not from apptainer/)."
  exit 1
fi
if [[ ! -f "$BASE_SIF" ]]; then
  echo "ERROR: $BASE_SIF not found in the repo root."
  echo "Build the molecular image first:  bash apptainer/build.sh"
  exit 1
fi

# Shared build-scratch setup (moves scratch off a small /tmp).
# shellcheck source=apptainer/_build_env.sh
source "$(dirname "${BASH_SOURCE[0]}")/_build_env.sh"

BUILD_OPTS=""
if [[ "$FAKEROOT" == true ]]; then
  BUILD_OPTS="--fakeroot"
fi
if [[ "$CLEAN" == true ]]; then
  BUILD_OPTS="$BUILD_OPTS --force"
fi

echo "============================================================"
echo "Building: $SIF"
echo "From:     $DEF (on $BASE_SIF)"
echo "Options:  ${BUILD_OPTS:-none}"
echo "Only the Quantum ESPRESSO env is solved and downloaded here."
echo "============================================================"

START=$(date +%s)
"$APPTAINER_CMD" build $BUILD_OPTS "$SIF" "$DEF"
END=$(date +%s)
echo ""
echo "Build complete in $(( (END - START) / 60 )) minutes."
ls -lh "$BASE_SIF" "$SIF"

if [[ "$RUN_TESTS" == true ]]; then
  echo ""
  echo "Running container %test section..."
  "$APPTAINER_CMD" test "$SIF"

  echo ""
  echo "Running the real pw.x tests (Si and Al; a few minutes)..."
  # Not --cleanenv: the image's own QUANTUI_PW_COMMAND / QUANTUI_PSEUDO_DIR
  # defaults come from its environment script either way.
  "$APPTAINER_CMD" exec --writable-tmpfs "$SIF" bash -c '
    cd /opt/quantui
    pip install pytest pytest-xdist -q 2>/dev/null
    python -m pytest tests/test_qe_engine.py -m qe -v --tb=short --override-ini="addopts=" -p no:cacheprovider
  '
fi

echo ""
echo "To run the container:"
echo "  apptainer run $SIF app    # Voilà widget UI (students)"
echo "  apptainer run $SIF        # JupyterLab (development)"
