#!/bin/sh
# MC36. Optional, workspace-local Ubuntu 24.04 Tk for WSL (Python 3.12 x86_64).
set -eu
base=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
local_tk="$base/work/MC36/tk_ubuntu/root/usr"
if [ -f "$local_tk/lib/python3.12/lib-dynload/_tkinter.cpython-312-x86_64-linux-gnu.so" ] &&
   python3 -c 'import platform,sys;sys.exit(not (sys.platform=="linux" and platform.machine()=="x86_64" and sys.version_info[:2]==(3,12)))'; then
    export LD_LIBRARY_PATH="$local_tk/lib/x86_64-linux-gnu:$local_tk/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export TCL_LIBRARY="$local_tk/share/tcltk/tcl8.6"
    export TK_LIBRARY="$local_tk/share/tcltk/tk8.6"
    if [ -f /mnt/c/Windows/Fonts/YuGothR.ttc ] && [ -z "${FONTCONFIG_FILE:-}" ]; then
        export FONTCONFIG_FILE="$base/engine/modelkit_wsl_fonts.conf"
    fi
    export PYTHONPATH="$local_tk/lib/python3.12:$local_tk/lib/python3.12/lib-dynload:$base/work/OS01/linux${PYTHONPATH:+:$PYTHONPATH}"
fi
export PYTHONPATH="$base${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
if [ "${1:-}" = "--python" ]; then
    shift
    exec python3 "$@"
fi
exec python3 -m halo.modelkit desk "$@"
