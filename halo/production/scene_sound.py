"""AP11。検査済みの人物映像へ、実際の接地に同期した足音と風音を付ける。"""
from fractions import Fraction
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess

import numpy as np

from .. import sound
from ..film import video
from ..game_review.plan import validate_out_dir
from . import recovery


def artifacts():
    return ["walk_sound.mp4", "mix.wav", "measurement.json"]


def contacts(stage, motion):
    """映像側で記録。カットの時間演出を反映した既存の接地判定を使う。"""
    from ..acoustics.scene import footsteps
    cfg = dict(cloth_motion=False, contacts=False, gear=0.)
    hits = [dict(frame=round(e["t"] * motion.fps), kind=e["kind"],
                 ground=e["ground"], gain=e["gain"])
            for e in footsteps(stage, motion, cfg) if e["kind"] in ("step", "land", "splash")]
    if hits:
        return sorted(hits, key=lambda e: e["frame"])
    # 短いカットの先頭で既に支持していた場合は、着地そのものと区別して残す。
    for side in "LR":
        if motion.touch[side][0]:
            x, y = motion.A["foot_" + side.lower()][0, :2]
            return [dict(frame=0, kind="support", ground=stage.world.underfoot(x, y), gain=.42)]
    return []


def _validate(job):
    effects, gain = job.get("effects"), job.get("gain")
    if (not isinstance(effects, (list, tuple)) or not effects
            or any(e not in ("step", "wind") for e in effects) or len(set(effects)) != len(effects)):
        raise ValueError("効果音は step（足音）と wind（風音）から重複せずに選んでください")
    if type(gain) not in (float, int) or not .1 <= gain <= 2:
        raise ValueError("効果音の倍率は0.1〜2です")
    levels = job.get("levels", {})
    if not isinstance(levels, dict) or any(k not in effects for k in levels):
        raise ValueError("個別の音量は指定した効果音ごとに設定してください")
    if levels and gain != 1:
        raise ValueError("効果音全体の倍率と個別の倍率は併用できません")
    if any(type(v) not in (float, int) or not .1 <= v <= 2 for v in levels.values()):
        raise ValueError("効果音ごとの倍率は0.1〜2です")
    frames, fps, sec = job.get("frames"), job.get("fps"), job.get("seconds")
    if (type(frames) is not int or type(fps) is not int or fps != 24
            or type(sec) not in (float, int) or not .25 <= sec <= 30
            or not math.isclose(frames / fps, sec, abs_tol=1e-8)):
        raise ValueError("音を付ける人物映像のコマ数・尺・fpsを確認してください")


def plan(film_job, effects, gain=1., *, levels=None):
    if film_job.get("kind") != "film":
        raise ValueError("効果音には先に人物映像の工程が必要です")
    job = {k: film_job[k] for k in ("project_file", "asset_digest", "frames", "fps", "seconds", "size")}
    job.update(kind="sound", effects=effects, gain=gain, requires=["sound", "movie"], encoders=["aac"],
               operations=["接地記録と尺を照合", "効果音を合成", "映像を再圧縮せず音声を追加", "映像と音声の同期を検査"])
    if levels is not None and levels != {}:
        job["levels"] = levels
    _validate(job)
    if "levels" in job:
        job["levels"] = levels.copy()
    job["effects"] = list(effects)
    return job


def _mix(job, events):
    from ..acoustics.render import inspect
    _validate(job)
    n = round(job["frames"] * sound.SR / job["fps"])
    mix = np.zeros((n, 2), np.float32)
    cues = []
    levels = job.get("levels", {})
    if "wind" in job["effects"]:
        # sound.Bank は作品の音源も読む。ここではエンジンの風の式だけを使う。
        for channel in (0, 1):
            wind = sound.ring(110, 420, 12, 1 + channel, (1, 2, 5), .5)
            mix[:, channel] = .25 * levels.get("wind", 1.) * np.resize(wind, n)
        mix[:960] *= np.linspace(0, 1, 960)[:, None]
    if "step" in job["effects"]:
        if not isinstance(events, list) or not events:
            raise ValueError("足音を合わせる接地コマがありません。映像工程の接地記録を確認してください")
        for i, event in enumerate(events):
            if not isinstance(event, dict):
                raise ValueError("接地記録の形式が不正です")
            frame, level = event.get("frame"), event.get("gain")
            if (type(frame) is not int or not 0 <= frame < job["frames"]
                    or event.get("ground") not in sound.GROUNDS
                    or event.get("kind") not in ("step", "land", "splash", "support")
                    or type(level) not in (int, float) or not 0 < level <= 1):
                raise ValueError("接地コマ・足元の種類・音量が不正です")
            start = round(frame * sound.SR / job["fps"])
            x = sound.step(event["ground"], start + i, land=event["kind"] == "land")
            count = min(len(x), n - start)
            mix[start:start + count] += (.86 * level * levels.get("step", 1.) * x[:count])[:, None]
            cues.append(dict(event, sample=start))
    mix[-480:] *= np.linspace(1, 0, 480)[:, None]
    mix *= job["gain"]
    limiter = min(1., .90 / max(1e-9, float(np.max(np.abs(mix)))))
    mix *= limiter
    info = inspect(mix)
    if not info["rms"] or info["over"]:
        raise ValueError("効果音が無音または過大です")
    details = dict(effects=job["effects"], gain=job["gain"], limiter=limiter, contacts=cues,
                   samples=n, sample_rate=sound.SR, levels=info)
    if levels:
        details["effect_levels"] = {name: levels.get(name, 1.) for name in job["effects"]}
    return mix, details


def _run(cmd):
    try:
        result = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, timeout=90)
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError("効果音の合成・検査が時間切れになりました") from exc
    if result.returncode or result.stderr.strip():
        raise RuntimeError("音声付き映像の処理に失敗しました " + result.stderr.decode("utf8", "replace")[:400])
    return result.stdout


def _probe(path, job, with_audio):
    # 圧縮済みの各コマを表示時刻ごとに照合。映像側で行った描画や復号は繰り返さない。
    fields = ("stream=index,codec_type,codec_name,width,height,avg_frame_rate,start_time,duration,"
              "channels,sample_rate:packet=stream_index,pts_time,data_hash")
    data = json.loads(_run([video.ffprobe(), "-v", "error", "-show_entries", fields,
                            "-show_data_hash", "sha256", "-of", "json", str(path)]))
    try:
        v, = (s for s in data["streams"] if s["codec_type"] == "video")
        audio = [s for s in data["streams"] if s["codec_type"] == "audio"]
        frames = [(p["pts_time"], p["data_hash"]) for p in data["packets"] if p["stream_index"] == v["index"]]
        if (len(frames) != job["frames"] or [v["width"], v["height"]] != job["size"]
                or Fraction(v["avg_frame_rate"]) != job["fps"] or len(audio) != int(with_audio)
                or abs(float(v["duration"]) - job["seconds"]) > .001
                or abs(float(v["start_time"])) > .001):
            raise ValueError
        if with_audio:
            a, = audio
            if (a["codec_name"] != "aac" or a["channels"] != 2 or int(a["sample_rate"]) != sound.SR
                    or abs(float(a["start_time"])) > .001
                    or abs(float(a["duration"]) - job["seconds"]) > 1024 / sound.SR):
                raise ValueError
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
        raise ValueError("映像・音声の開始時刻、尺、形式またはコマ数が不一致です") from exc
    return sha256(json.dumps(frames).encode()).hexdigest(), audio


def _verify(path, job, before, mix):
    after, audio = _probe(path, job, True)
    if after != before:
        raise ValueError("音声追加の前後で映像データまたはコマの表示時刻が変わりました")
    raw = _run([video.ffmpeg(), "-v", "error", "-xerror", "-i", str(path),
                "-map", "0:a:0", "-f", "f32le", "-"])
    decoded = np.frombuffer(raw, dtype="<f4").reshape(-1, 2)
    # AACの末尾の詰め物は最大1ブロック。先頭から位相をずらさず比較する。
    if not len(mix) <= len(decoded) < len(mix) + 1024:
        raise ValueError("復号音声の標本数が映像の長さと合いません")
    y = decoded[:len(mix)]
    dot = lambda a, b: float(np.sum(a * b, dtype=np.float64))
    similarity = dot(mix, y) / max(1e-12, math.sqrt(dot(mix, mix) * dot(y, y)))
    if not math.isfinite(similarity) or similarity < .85 or np.max(np.abs(y)) >= 1:
        raise ValueError("復号音声の同期・音量を確認できません")
    return dict(video_unchanged=True, video_sha256=after, audio=audio[0],
                decoded_samples=len(decoded), similarity=similarity)


def execute(source, job, out):
    """再開にも同じ映像フォルダと計画を使用。映像・原本は読み取りのみ。"""
    from scipy.io import wavfile
    _validate(job)
    folder = Path(source).resolve()
    out = validate_out_dir(Path(job["project_file"]), out)
    if job.get("kind") != "sound" or out.is_relative_to(folder):
        raise ValueError("効果音工程は映像工程とは別の新規フォルダに出力してください")
    movie, measurement = "walk.mp4", "measurement.json"
    hashes = recovery.files(folder, [movie, measurement])
    expected = job.get("film_hashes", hashes)
    if not isinstance(expected, dict) or any(expected.get(k) != v for k, v in hashes.items()):
        raise ValueError("検査済みの歩行映像または接地記録と一致しません")
    film = json.loads((folder / measurement).read_bytes())
    fields = ("frames", "fps", "seconds", "size")
    if not isinstance(film, dict) or any(film.get(k) != job[k] for k in fields):
        raise ValueError("入力映像の検査記録と音響計画が一致しません")
    before, _ = _probe(folder / movie, job, False)
    mix, details = _mix(job, film.get("contacts"))
    out.mkdir(parents=True, exist_ok=False)
    mp4, wav, report = (out / name for name in artifacts())
    # 新規フォルダでも、合成中に同名で保存された音や記録は置き換えない。
    with wav.open("xb") as output:
        wavfile.write(output, sound.SR, mix)
    wav_state = video._file_state(wav, writing=True)
    rate, saved = wavfile.read(wav)
    if rate != sound.SR or not np.array_equal(saved, mix):
        raise ValueError("WAVの再読込結果が不一致です")
    if video._file_state(mp4) is not None:
        raise FileExistsError(f"同名の音声付き映像があります {mp4}")
    _run([video.ffmpeg(), "-v", "error", "-xerror", "-n", "-i", str(folder / movie), "-i", str(wav),
          "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
          "-movflags", "+faststart", str(mp4)])
    movie_state = video._file_state(mp4, writing=True)
    details.update(_verify(mp4, job, before, mix))
    if hashes != recovery.files(folder, [movie, measurement]):
        raise ValueError("効果音の合成中に入力映像または接地記録が変わりました")
    details.update({k: job[k] for k in fields}, source_hashes=hashes)
    # 検査後に別保存が届いた版に、直前の照合結果を付けない。
    for path, checked in ((wav, wav_state), (mp4, movie_state)):
        if checked is None or video._file_state(path, writing=True) != checked:
            raise ValueError(f"効果音の検査中に出力が変わりました {path}")
    recovery.save(report, details, new=True)
    return dict(executed=True, checked=True, ok=True, issues=[], artifacts=artifacts(), details=details)
