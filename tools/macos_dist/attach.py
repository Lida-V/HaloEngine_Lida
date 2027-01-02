"""Append the verified Apple Silicon ZIP to the existing v1.2.0.0 release."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

REPO = "Lida-V/HaloEngine_Lida"
TAG = "v1.2.0.0"
ENDPOINT = "repos/" + REPO + "/releases/507375697"
SOURCE = "LidaHaloEngine-v1.2.0.0-Release.zip"
SOURCE_DIGEST = "sha256:88b75cdd04eb695800f4c34715abba19d79fb34737741210f485d6ff4faf2dd9"
MAC = "LidaHaloEngine-v1.2.0.0-macOS-arm64.zip"
EXPECTED = "3a23364bc7e72208a58e80cb28eabbdf2bdf3b981abc865ef14e22eb4dd50517"
URL = "https://github.com/" + REPO + "/releases/download/" + TAG + "/" + MAC

def fetch():
    release = json.loads(subprocess.check_output(["gh", "api", ENDPOINT]))
    assert release["tag_name"] == TAG and not release["draft"]
    source, = [x for x in release["assets"] if x["name"] == SOURCE]
    assert source["id"] == 988404508 and source["digest"] == SOURCE_DIGEST
    return release

def update(body, size):
    old = [s for s in body.splitlines() if s.startswith("- Apple Silicon") and "v1.0.2.0-macOS-arm64.zip" in s]
    assert len(old) == 3
    notes = [
        "Unzip and move HaloStudio.app to Applications. Ad-hoc signed, no Apple notarization. macOS may block first launch. MP4 export requires FFmpeg and ffprobe.",
        "解凍後に HaloStudio.app を「アプリケーション」に移します。アドホック署名のみで Apple 公証は未実施のため、初回起動時に macOS がブロックする場合があります。MP4 出力には FFmpeg と ffprobe が必要です。",
        "解压后将 HaloStudio.app 移至「应用程序」。应用仅采用临时签名，未经 Apple 公证，首次启动可能被 macOS 阻止。导出 MP4 需要 FFmpeg 和 ffprobe。",
    ]
    for line, note in zip(old, notes):
        body = body.replace(line, f"- [HaloStudio.app v1.2.0.0 · Apple Silicon · macOS 15.0+]({URL}) ({size:,} bytes)\n- SHA-256: `{EXPECTED}`\n- {note}", 1)
    assert body.count(URL) == 3
    return body

def publish(folder):
    if not __debug__ or os.environ["GITHUB_REPOSITORY"] != REPO or os.environ["GITHUB_REF"] != "refs/heads/build/os10-publish-mac1200":
        raise RuntimeError("Unexpected workflow")
    path = folder / MAC
    with path.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == EXPECTED
    assert (folder/"minimum.txt").read_text().strip() == "15.0"
    size = path.stat().st_size
    release = fetch()
    body = update(release["body"], size)
    existing = [x for x in release["assets"] if x["name"] == MAC]
    if not existing:
        subprocess.run(["gh", "release", "upload", TAG, "-R", REPO, str(path)], check=True)
    current = fetch()
    asset, = [x for x in current["assets"] if x["name"] == MAC]
    assert asset["digest"] == "sha256:"+EXPECTED and asset["size"] == size and asset["state"] == "uploaded"
    assert asset["browser_download_url"] == URL
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["gh", "release", "download", TAG, "-R", REPO, "-p", MAC, "-D", tmp], check=True)
        with (Path(tmp)/MAC).open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == EXPECTED
    print("RELEASE VERIFIED", MAC, size, EXPECTED, flush=True)
    assert fetch()["body"] == release["body"]
    subprocess.run(["gh", "api", ENDPOINT, "-X", "PATCH", "--input", "-", "--silent"],
                   input=json.dumps({"body":body}).encode(), check=True)
    assert fetch()["body"].splitlines() == body.splitlines()
    print("PUBLISHED", URL)

if __name__ == "__main__":
    publish(Path(sys.argv[1]))
