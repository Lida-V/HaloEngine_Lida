"""Archive only the reviewed public commit. Run in a fresh checkout."""
import hashlib
import json
import subprocess
import zipfile
from pathlib import Path

BASE = "4b3596556d124c923eb4ac9b9eb6089c60260585"
COMMIT = "bb526671dc4170aa9fae69cf6f35a5af470ab0bd"
NAME = "LidaHaloEngine-v1.0.2.0"
root = Path("engine-src")
def git(*args):
    return subprocess.check_output(["git", "-C", root, *args])

assert git("rev-parse", "HEAD").decode().strip() == BASE
assert not git("status", "--porcelain")
git("fetch", "--depth=1", "origin", COMMIT)
git("checkout", "--detach", COMMIT)
assert git("rev-parse", "HEAD").decode().strip() == COMMIT
assert not git("status", "--porcelain")
version = NAME.split("-v")[1]
assert (root/"VERSION").read_text().strip() == version == json.loads((root/"release_edition.json").read_text())["version"]
assert (root/"CHANGELOG.md").read_text().split("\n## ", 1)[1].startswith(version+" ")
assert "v"+version+" " in json.loads((root/"assets/release_manifest.json").read_text())["description"]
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
digest = hashlib.sha256(dest.read_bytes()).hexdigest()
Path("source.sha256").write_text(digest+"\n", "ascii")
print("SOURCE", dest, len(paths), dest.stat().st_size, digest)
