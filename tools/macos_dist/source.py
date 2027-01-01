"""Archive only the reviewed public commit. Run in a fresh checkout."""
import hashlib
import subprocess
import zipfile
from pathlib import Path

COMMIT = "da16c112e54e68935cd25eab294df60ef31a0062"
NAME = "LidaHaloEngine-v1.0.0.0"
root = Path("engine-src")
def git(*args):
    return subprocess.check_output(["git", "-C", root, *args])

assert git("rev-parse", "HEAD").decode().strip() == COMMIT
assert not git("status", "--porcelain")
paths = git("ls-files", "-z").decode().strip("\0").split("\0")
assert len(paths) == 1933 and "engine/HaloStudio.sh" in paths
assert not any(p.startswith((".github/workflows/", "work/", "tests/")) for p in paths)
dest = Path(NAME + "-Release.zip")
with zipfile.ZipFile(dest, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=7) as archive:
    for path in paths:
        f = root/path
        assert f.is_file() and not f.is_symlink()
        z = zipfile.ZipInfo(NAME + "/" + path, (2027, 1, 2, 0, 0, 0))
        z.external_attr = (0o100755 if path.endswith(".sh") else 0o100644) << 16
        archive.writestr(z, f.read_bytes(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=7)
with zipfile.ZipFile(dest) as archive:
    assert len(archive.infolist()) == len(paths)
    for path in paths:
        assert archive.read(NAME + "/" + path) == (root/path).read_bytes(), path
    archive.extractall("check")
subprocess.run(["python3", "-S", "-m", "halo", "capabilities", "--check", "--json"],
               check=True, stdout=subprocess.DEVNULL, cwd=Path("check")/NAME)
subprocess.run(["python3", "-c", "from halo.core import projects,calc; assert projects.is_release_mode(); assert calc.load().hc_calc()==1"],
               cwd=Path("check")/NAME, check=True)
print("SOURCE", dest, len(paths), dest.stat().st_size, hashlib.sha256(dest.read_bytes()).hexdigest())
