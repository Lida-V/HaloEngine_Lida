"""Publish one new tag only after checking both assets. Never replace an existing release."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

REPO = "Lida-V/HaloEngine_Lida"
TAG = "v1.0.2.0"
COMMIT = "4b3596556d124c923eb4ac9b9eb6089c60260585"
SOURCE = f"LidaHaloEngine-{TAG}-Release.zip"
MAC = f"LidaHaloEngine-{TAG}-macOS-arm64.zip"
BASE = f"https://github.com/{REPO}/releases/download/{TAG}"

def api(path, *args):
    return json.loads(subprocess.check_output(["gh", "api", "repos/"+REPO+"/"+path, *args]))

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def check(release, paths):
    assert release["tag_name"] == TAG and release["target_commitish"] == COMMIT
    assert len(release["assets"]) == len(paths)
    for item in release["assets"]:
        path = paths[item["name"]]
        sha = digest(path)
        assert item["size"] == path.stat().st_size and item["state"] == "uploaded"
        assert item["digest"] == "sha256:"+sha and sha in release["body"]
        with tempfile.TemporaryFile() as f:
            subprocess.run(["gh", "api", "repos/"+REPO+"/releases/assets/"+str(item["id"]),
                            "-H", "Accept: application/octet-stream"], stdout=f, check=True)
            f.seek(0)
            assert hashlib.file_digest(f, "sha256").hexdigest() == sha
        print("RELEASE VERIFIED", path.name, item["size"], sha, "draft", release["draft"], flush=True)

def publish(folder):
    if (not __debug__ or os.environ["GITHUB_REPOSITORY"] != REPO or
            os.environ["GITHUB_REF"] != "refs/heads/build/os10-v1020" or os.environ["ENGINE_SHA"] != COMMIT):
        raise RuntimeError("Unexpected release environment")
    paths = {n: folder/n for n in (SOURCE, MAC)}
    assert api("branches/main")["commit"]["sha"] == COMMIT
    assert not any(r["tag_name"] == TAG for r in api("releases?per_page=100"))
    assert not any(r["ref"] == "refs/tags/"+TAG for r in api("git/matching-refs/tags/"+TAG))
    assert digest(paths[SOURCE]) == (folder/"source.sha256").read_text().strip()
    assert (folder/"minimum.txt").read_text().strip() == "15.0"
    notes = folder/"release.md"
    body = f"""## LidaHaloEngine {TAG}

[Source ZIP / 全OS共通ソース]({BASE}/{SOURCE}) · [HaloStudio.app / Apple Silicon, macOS 15.0+]({BASE}/{MAC})

macOS・Linux の計算ライブラリの読み込み、作品の外部保存、ツール検出を修正しました。旧版内の作品を保全し、新しい場所に展開してください。

Mac では専用 ZIP を展開し、HaloStudio.app を「アプリケーション」に移して開きます。Python、Tk、NumPy、SciPy、Pillow、SDL3、MoltenVK は同梱。MP4 出力には別途 FFmpeg と ffprobe が必要です。アドホック署名のみで Apple の公証は未実施です。初回起動時に macOS がブロックする場合があります。[Apple の案内](https://support.apple.com/ja-jp/guide/mac-help/mh40616/mac)

This patch fixes native library loading on macOS and Linux, project storage and tool detection. Back up projects kept inside older installations. Unpack into a new directory. On Apple Silicon, move HaloStudio.app to Applications. MP4 export needs external FFmpeg and ffprobe. The app has an ad-hoc signature and no Apple notarization. Gatekeeper may block first launch.

[Source commit](https://github.com/{REPO}/commit/{COMMIT}) · [Verification](https://github.com/{REPO}/actions/runs/{os.environ['GITHUB_RUN_ID']})

### SHA-256

"""
    for name, path in paths.items():
        body += f"- [{name}]({BASE}/{name}) ({path.stat().st_size:,} bytes)  \n  `{digest(path)}`\n"
    notes.write_text(body, "utf8")
    subprocess.run(["gh", "release", "create", TAG, "-R", REPO, "--draft", "--target", COMMIT,
                    "--title", "LidaHaloEngine "+TAG, "--notes-file", str(notes), *map(str, paths.values())], check=True)
    draft, = [r for r in api("releases?per_page=100") if r["tag_name"] == TAG]
    assert draft["draft"]
    check(draft, paths)
    endpoint = "releases/"+str(draft["id"])
    live = api(endpoint, "-X", "PATCH", "-F", "draft=false", "-f", "make_latest=true")
    assert not live["draft"] and api("git/ref/tags/"+TAG)["object"]["sha"] == COMMIT
    check(live, paths)
    print("PUBLISHED", live["html_url"])

if __name__ == "__main__":
    # Existing tag. Validate artifacts only, leaving the live assets untouched.
    folder = Path(sys.argv[1])
    assert digest(folder/SOURCE) == (folder/"source.sha256").read_text().strip()
    assert (folder/"minimum.txt").read_text().strip() == "15.0"
    print("Rebuild for manual release review", digest(folder/MAC))
