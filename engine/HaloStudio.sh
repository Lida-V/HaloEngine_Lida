#!/bin/sh
# Launch the hub from any working directory, including a ZIP without Unix mode bits.
set -eu
cd "$(dirname "$0")/.."
py=${HALO_PYTHON:-}
if [ -z "$py" ]; then
    if [ -x .venv/bin/python ]; then py=.venv/bin/python; else py=python3; fi
fi
case ${1:-} in
    --check) exec "$py" -m halo doctor --only compute render sdl movie --run ;;
    --build-calc) exec "$py" engine/build_calc.py ;;
    "") ;;
    *) echo 'Usage: sh engine/HaloStudio.sh [--check | --build-calc]' >&2; exit 2 ;;
esac
"$py" -c 'import tkinter, numpy, scipy, PIL' || {
    echo 'Check Python, Tk and requirements.txt with the same interpreter (see README).' >&2
    exit 1
}
exec "$py" -m halo.ui.hub
