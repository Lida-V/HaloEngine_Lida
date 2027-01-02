"""Start the embedded studio in its own writable, versioned engine directory."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import traceback
from zipfile import ZipFile

res = Path(__file__).resolve().parent
support = Path.home() / "Library/Application Support/LidaHaloEngine"
release = json.loads((res / "payload.json").read_text("utf8"))


def prepare():
    # Finder may launch two copies concurrently. Never overwrite an existing engine.
    support.mkdir(parents=True, exist_ok=True)
    dest = support / ("Engine-" + release["digest"][:16])
    marker = dest / ".installed"
    if not dest.exists():
        with tempfile.TemporaryDirectory(dir=support, prefix=".install-") as tmp:
            payload = res / "engine.zip"
            with payload.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != release["digest"]:
                    raise ValueError("Invalid application archive")
            with ZipFile(payload) as z:
                z.extractall(Path(tmp) / "payload")
            src = Path(tmp) / "payload" / release["folder"]
            (src / marker.name).write_text(release["digest"], "ascii")
            try:
                src.rename(dest)
            except OSError:
                if not marker.is_file():
                    raise
    if not marker.is_file() or marker.read_text("ascii") != release["digest"]:
        raise RuntimeError(f"Check the installation directory: {dest}")
    os.chdir(dest)
    sys.path.insert(0, str(dest))
    for k in tuple(os.environ):
        if k.startswith("PYTHON") or k in ("VIRTUAL_ENV", "SDL_VULKAN_LIBRARY", "HALO_ALLOW_INTERNAL_PROJECTS"):
            os.environ.pop(k, None)
    os.environ.update(PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1",
                      HALO_RENDER="sdl", HALO_RELEASE_MODE="1",
                      HALO_SDL=str(res / "native/libSDL3.dylib"),
                      HALO_VULKAN=str(res / "native/libMoltenVK.dylib"))
    os.environ.setdefault("HALO_LICENSE_PATH", str(support / "halo_license.json"))
    lib = res / "python/lib"
    for key, pattern, init in (("TCL_LIBRARY", "tcl*", "init.tcl"), ("TK_LIBRARY", "tk*", "tk.tcl")):
        os.environ[key] = str(next(p for p in lib.glob(pattern) if (p/init).is_file()))
    return dest


def start():
    root = prepare()
    import tkinter as tk
    from tkinter import messagebox
    if sys.argv[1:2] == ["--cli"]:
        return subprocess.call([sys.executable, "-m", "halo", *sys.argv[2:]])
    from halo.ui.hub import Hub
    if sys.argv[1:2] in (["--smoke"], ["--gui-smoke"]):
        import ctypes
        from halo.core import calc, projects
        from PIL import ImageTk
        from scipy import linalg
        import numpy as np
        assert calc.load().hc_calc() == 1 and projects.is_release_mode()
        assert (root / "projects/sample/project.json").is_file()
        assert np.allclose(linalg.inv(np.eye(2)), np.eye(2))
        for k in ("HALO_SDL", "HALO_VULKAN"):
            ctypes.CDLL(os.environ[k])
        from halo.core import native
        contact = native.load("contact")
        ptr = ctypes.c_void_p
        contact.cloth_new.argtypes = [ctypes.c_int, ctypes.c_int, ptr, ptr]
        contact.cloth_new.restype = ptr
        contact.cloth_free.argtypes = [ptr]
        contact.cloth_free.restype = None
        v = np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.],[1.,0.,1.],[0.,1.,1.]])
        t = np.array([[0,1,2,0],[3,4,5,1]], dtype=np.int32)
        cloth = contact.cloth_new(len(v),len(t),v.ctypes.data,t.ctypes.data)
        assert cloth
        contact.cloth_free(cloth)
        print("CONTACT OK", contact._name, flush=True)
        print("BUNDLE OK", sys.executable, tk.Tcl().eval("info library"), flush=True)
        subprocess.run([sys.executable, "-m", "halo", "capabilities", "--check", "--json"],
                       check=True, stdout=subprocess.DEVNULL)
        if sys.argv[1] == "--smoke":
            return 0

    class Studio(Hub):
        def _run_doctor(self):
            # Finder provides no terminal. Display the CLI report without blocking the hub.
            report = support / "doctor.txt"
            with report.open("w", encoding="utf8") as f:
                proc = subprocess.Popen([sys.executable, "-m", "halo", "doctor"],
                                        stdout=f, stderr=subprocess.STDOUT)
            def ready():
                if proc.poll() is None:
                    self.root.after(250, ready)
                else:
                    subprocess.Popen(["/usr/bin/open", "-t", str(report)])
            ready()

    win = tk.Tk()
    app = Studio(win)
    if sys.argv[1:2] == ["--gui-smoke"]:
        win.update()
        assert win.winfo_ismapped() and app.projects and win.winfo_children()
        from halo import i18n
        assert i18n.get_lang() == os.environ["HALO_LANG"]
        print("HUB WINDOW OK", i18n.get_lang(), win.winfo_width(), win.winfo_height(), len(app.projects), flush=True)
        win.destroy()
        return 0
    win.mainloop()
    return 0


if __name__ == "__main__":
    try:
        sys.exit(start())
    except Exception:
        traceback.print_exc()
        if sys.argv[1:2] not in (["--smoke"], ["--gui-smoke"], ["--cli"]):
            from tkinter import messagebox
            messagebox.showerror("HaloStudio", traceback.format_exc()[-1600:])
        sys.exit(1)
