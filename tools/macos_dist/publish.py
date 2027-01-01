"""Publish verified assets to the existing release only. Preserve unrelated notes and assets."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

REPO = "Lida-V/HaloEngine_Lida"
TAG = "v1.0.0.0"
RID = 506307637
OLD = 985117338
OLD_SHA = "7b1dc4289559254ffbee78a544096889e22b8b2531a2f723df1d66cbd1fb76c4"
COMMIT = "da16c112e54e68935cd25eab294df60ef31a0062"
SOURCE = "LidaHaloEngine-v1.0.0.0-Release.zip"
MAC = "LidaHaloEngine-v1.0.0.0-macOS-arm64.zip"
assert os.environ["GITHUB_REPOSITORY"] == REPO
assert os.environ["GITHUB_REF"] == "refs/heads/build/os10-dist-0102"

def api(suffix, method="GET", **params):
    args = ["gh", "api", "--method", method, "repos/" + REPO + "/releases/" + suffix]
    data = None
    if params:
        args.extend(["--input", "-"])
        data = json.dumps(params).encode()
    out = subprocess.check_output(args, input=data)
    return json.loads(out) if out.strip() else None

def release():
    r = api(str(RID))
    assert r["tag_name"] == TAG and not r["draft"] and not r.get("immutable")
    return r

def lookup(data, name):
    return next((item for item in data["assets"] if item["name"] == name), None)

def rename(item, name):
    return api("assets/" + str(item["id"]), "PATCH", name=name)

def verify(item, digest, size):
    assert item["state"] == "uploaded" and item["size"] == size and item["digest"] == "sha256:" + digest
    with tempfile.TemporaryDirectory() as td:
        subprocess.run(["gh", "release", "download", TAG, "-R", REPO, "-p", item["name"], "-D", td], check=True)
        assert hashlib.sha256((Path(td)/item["name"]).read_bytes()).hexdigest() == digest
    print("RELEASE VERIFIED", item["name"], size, digest, flush=True)

def main(path):
    assert path.name in (SOURCE, MAC)
    data = release()
    name = path.name
    size = path.stat().st_size
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    old = lookup(data, name)
    if old and old["digest"] == "sha256:" + digest:
        verify(old, digest, size)
        print("Already published")
        return
    body = data["body"]
    url = f"https://github.com/{REPO}/releases/download/{TAG}/{name}"
    if name == SOURCE:
        assert old and old["id"] == OLD and old["digest"] == "sha256:" + OLD_SHA
        assert body.count(OLD_SHA) == body.count("117,563,665") == 1
        body = body.replace(OLD_SHA, digest).replace("117,563,665", f"{size:,}")
        body = body.replace("`"+SOURCE+"`", "[`"+SOURCE+"`]("+url+")", 1)
        marker = "### First Step"
        assert marker in body
        note = ("**2027-01-02** · [Fixed source](https://github.com/" + REPO + "/commit/" + COMMIT + ") "
                "· Corrected macOS/Linux libraries, project storage and tool detection. "
                "Use the attached ZIP. GitHub’s automatic source archives still refer to the original tag.\n\n"
                "Mac・Linux の計算ライブラリ、作品保存、ツール検出を修正しました。下部の自動生成 Source code は旧タグの内容です。"
                "添付の修正版 ZIP を別のフォルダに展開し、旧フォルダ内の自作作品を保全してください。\n\n")
        body = body.replace(marker, note + marker, 1)
    else:
        assert not old and COMMIT in body
        minimum = path.with_name("minimum.txt").read_text().strip()
        assert all(x.isdigit() for x in minimum.split("."))
        text = (f"### [HaloStudio.app · Apple Silicon · macOS {minimum}+]({url})\n\n"
                f"`{MAC}` ({size:,} bytes)  \n**SHA-256** `{digest}`\n\n"
                "Unzip, move HaloStudio.app to Applications and open it. Includes Python, Tk, NumPy, SciPy, Pillow, SDL3 and MoltenVK. "
                "Video export requires external FFmpeg and ffprobe. Ad-hoc signed, not Apple notarized. Gatekeeper may block first launch.\n\n"
                "解凍後に HaloStudio.app を「アプリケーション」に移して開きます。Python・Tk・数値計算・画像処理・SDL3・MoltenVK は同梱。"
                "MP4 出力には別途 FFmpeg と ffprobe が必要です。アドホック署名で Apple 公証は未実施のため、初回起動時に macOS がブロックする場合があります。"
                " [Apple Support](https://support.apple.com/guide/mac-help/mh40616/mac)\n\n")
        marker = "### First Step"
        assert marker in body
        body = body.replace(marker, text + marker, 1)
    # Upload and read back first. Never clobber the only copy.
    temp = "check-" + os.environ["GITHUB_RUN_ID"] + "-" + name
    staged = path.with_name(temp)
    staged.hardlink_to(path)
    subprocess.run(["gh", "release", "upload", TAG, "-R", REPO, str(staged)], check=True)
    uploaded = lookup(release(), temp)
    assert uploaded
    moved = renamed = False
    try:
        verify(uploaded, digest, size)
        current = release()
        assert current["body"] == data["body"]
        assert (lookup(current, name) or {}).get("id") == (old or {}).get("id")
        if old:
            rename(old, "previous-" + str(OLD) + "-" + name)
            moved = True
        rename(uploaded, name)
        renamed = True
        live = lookup(release(), name)
        assert live["id"] == uploaded["id"]
        verify(live, digest, size)
        assert release()["body"] == data["body"]
        api(str(RID), "PATCH", body=body)
        assert digest in release()["body"]
    except Exception:
        if digest not in release()["body"]:
            if renamed:
                rename(uploaded, temp)
            if moved:
                rename(old, name)
            api("assets/" + str(uploaded["id"]), "DELETE")
        raise
    if moved:
        assert lookup(release(), name)["id"] == uploaded["id"]
        api("assets/" + str(OLD), "DELETE")
    print("PUBLISHED", name, digest)

if __name__ == "__main__":
    main(Path(sys.argv[1]))
