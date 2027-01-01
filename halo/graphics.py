# Copyright (c) 2026 Lida
"""遊ぶときの設定。作品の look、映像、造形の確認図には書き戻さない。"""
import ctypes
from threading import local
import json
import math
import os
import stat
import sys
import tempfile
import time
from collections import defaultdict, deque
from dataclasses import asdict, dataclass, replace, field
from pathlib import Path

import numpy as np

LEVELS = ("low", "standard", "high", "custom")
EFFECTS = ("bounce", "contact", "reflect", "aperture", "bloom")
RANGES = dict(exposure=(-4,4), saturation=(0,2), haze=(0,5), vignette=(0,1),
              bounce=(0,1), contact=(0,1), reflect=(0,1), aperture=(0,32),
              bloom=(0,2), shadow_far=(10,100), lamp_shadows=(0,4))


def _state(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_mode


def save_state(path):
    """画面設定・カメラの保存前後で、別の書き込みやリンクへの差し替えを調べる。"""
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError(f"リンクや通常ファイル以外には保存できません（{path}）")
    if not info.st_mode & 0o222:
        raise PermissionError(f"読み取り専用です（{path}）")
    return _state(info)


def read_saved_json(path, *, array=False, label=None):
    """設定や編集履歴の読み取り中に別の版に替わったら使わない。"""
    label = label or ("編集履歴" if array else "画面設定")
    raw = read_saved_bytes(path, label=label)
    return read_for_save(raw.decode("utf-8-sig"), array=array)


def read_saved_bytes(path, *, label):
    """改行やBOMを含め、外部編集の照合に使える形で読み取る。"""
    def version(info):
        return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns

    def opener(name, flags):
        # 直前に名前付きパイプへ替わっても書き手を待たない。
        return os.open(name, flags | getattr(os, "O_NONBLOCK", 0))

    before = path.stat()
    if not stat.S_ISREG(before.st_mode):
        raise ValueError(f"{label}は通常ファイルを指定してください（{path}）")
    with open(path, "rb", opener=opener) as stream:
        opened = os.fstat(stream.fileno())
        # Windowsではstatとfstatでctimeの意味が違うため、同じ方法での再確認に使う。
        if not stat.S_ISREG(opened.st_mode) or version(opened)[:4] != version(before)[:4]:
            raise ValueError(f"開いた{label}が違います（{path}）")
        raw = stream.read()
        if (len(raw) != before.st_size or version(os.fstat(stream.fileno())) != version(opened)
                or version(path.stat()) != version(before)):
            raise ValueError(f"読み込み中に{label}が変わりました（{path}）")
    return raw


def read_for_save(text, *, array=False):
    """重複や表現できない数値を読み飛ばして保存し直さない。"""
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"同じ項目が重複しています（{key}）")
            result[key] = value
        return result

    def finite(token):
        value = float(token)
        if not math.isfinite(value):
            raise ValueError("保存元に有限でない数値があります")
        return value

    try:
        obj = json.loads(text, object_pairs_hook=unique, parse_constant=finite, parse_float=finite)
        # \u で書かれた片側だけのサロゲートは、設定を更新する前に検出する。
        if "\\u" in text:
            json.dumps(obj, ensure_ascii=False).encode("utf8")
    except UnicodeEncodeError as error:
        raise ValueError("保存元にUTF-8で表せない文字があります") from error
    except RecursionError as error:
        raise ValueError("保存元の項目が深すぎます") from error
    if array is not None and not isinstance(obj, list if array else dict):
        raise ValueError("保存元の形式を確認してください")
    return obj


def _rename_mac(src, dest, *, swap):
    from . import file_move
    (file_move.swap if swap else file_move.move_new)(src, dest)


def _same_json(path, expected, data):
    # 改名でctimeは変わる。識別情報と時刻だけでは同じ長さの編集を区別できない。
    now = save_state(path)
    if (now is not None and now[:4] == expected[:4] and now[-1] == expected[-1]
            and read_saved_bytes(path, label="保存内容") == data and save_state(path) == now):
        return now
    return None


def _remove_checked(temp, checked, data, *, destination=None):
    # 保存先の再確認中にも、交換後の一時名に別の保存が入ることがある。
    from .file_move import move_new
    if save_state(temp) != checked:
        raise ValueError("照合後に一時ファイルが変更されました")
    # 確認済みの名前を直接消さず、実際に取り出せたファイルをもう一度照合する。
    aside = temp.with_name(f".halo-json-{os.urandom(12).hex()}.tmp")
    try:
        move_new(temp, aside)
    except OSError as error:
        if os.path.lexists(aside):
            raise OSError(f"移動結果を確認してください。{temp} と {aside}（{error}）") from error
        raise
    try:
        verified = _same_json(aside, checked, data)
        if verified is None:
            raise ValueError(f"片付け直前に変更されたファイルを残しました（{temp}）")
        if destination is not None:
            # 原本を取り出して読み直す間にも、確定した保存先は移動・編集され得る。
            path, placed = destination
            if save_state(path) != placed or save_state(aside) != verified:
                raise ValueError("片付け中に保存先か原本が変更されました。原本を残しました")
        aside.unlink()
    except (OSError, ValueError) as error:
        try:
            move_new(aside, temp)
        except OSError as restore:
            raise OSError(f"{error}。元に戻せません。{temp} と {aside} を確認してください（{restore}）") from restore
        raise
    if os.path.lexists(temp):
        raise ValueError(f"片付け中に同名で保存されたファイルを残しました（{temp}）")


def _finish_mac(temp, path, ready, data, before, original):
    try:
        placed = _same_json(path, ready, data)
        if placed is None:
            raise ValueError("保存直後に内容が変更されました")
        if before is None:
            return placed
        try:
            checked = _same_json(temp, before, original)
        except (PermissionError, ValueError):
            # 交換直前に読み取り専用や別名つきになった原本も元の場所へ戻す。
            if not stat.S_ISREG(temp.lstat().st_mode):
                raise
            checked = None
        if checked is not None:
            # 交換前の原本を読み戻す間に、保存先が別の版に替わることもある。
            if save_state(path) != placed:
                raise ValueError("原本の照合中に保存先が変更されました")
            _remove_checked(temp, checked, original, destination=(path, placed))
            return placed
        # 直前に保存された別の作品を戻す。巻き戻しの途中にも保存が入ることがある。
        if not _same_json(path, ready, data):
            raise ValueError("入れ替え後に保存先が変更されました")
        _rename_mac(temp, path, swap=True)
        checked = _same_json(temp, ready, data)
        if checked is None:
            raise ValueError("元に戻す途中で内容が変更されました")
        _remove_checked(temp, checked, data)
    except (ValueError, OSError) as error:
        places = f"{path} と {temp}" if before is not None else str(path)
        raise ValueError(f"保存結果を確認してください。{places}（{error}）") from error
    raise ValueError(f"保存直前の別の変更を元に戻しました。再読込してください（{path}）")


def _cleanup_temp(temp, owner, payload, *, written):
    """読み戻し中に一時名へ書かれた別の保存は残す。"""
    try:
        before = temp.lstat()
        if not os.path.samestat(owner, before) or not before.st_mode & 0o222:
            return
        # write・flush が失敗すると、同じ実体に後から書かれた別の保存も残り得る。
        # 失敗前に書けた先頭部分か、書き終えた全内容と一致するときだけ片付ける。
        if before.st_size > len(payload) or (written and before.st_size != len(payload)):
            return
        if read_saved_bytes(temp, label="一時ファイル") != payload[:before.st_size]:
            return
        after = temp.lstat()
    except FileNotFoundError:
        return
    if _state(before) != _state(after):
        return
    if sys.platform == "darwin":
        _remove_checked(temp, _state(after), payload[:after.st_size])
    else:
        # Linuxの初回保存では、保存先と一時名が一時的に同じ実体を指す。
        temp.unlink(missing_ok=True)


def _save_folder(path):
    """初回保存には照合できる原本がない。準備を始めたときの親を記録する。"""
    parent = path.parent.resolve(strict=True)
    return parent, parent.stat()


def save_json(path, data, before, *, indent, array=False, folder=None):
    """同じ場所で書き終えてから入れ替える。容量不足でも元の作品を切り詰めない。"""
    folder = folder or _save_folder(path)
    try:
        if array:
            if not isinstance(data, list):
                raise ValueError("編集履歴は配列で指定してください")
            text = "[\n" + ",\n".join(json.dumps(item, ensure_ascii=False, allow_nan=False)
                                       for item in data) + "\n]\n"
        else:
            text = json.dumps(data, ensure_ascii=False, indent=indent, allow_nan=False)
    except (RecursionError, TypeError) as error:
        raise ValueError("保存する設定をJSONに変換できません") from error
    return save_json_text(path, text, before, array=array, folder=folder)


def save_json_text(path, text, before, *, array=False, validate=None, lf=False, folder=None):
    """整形済みのJSONを検査し、保存前の版と照合してから入れ替える。"""
    parent, expected = folder or _save_folder(path)
    selected = path.parent

    def check_folder():
        if not os.path.samestat(expected, selected.stat()) or not os.path.samestat(expected, parent.stat()):
            raise ValueError(f"保存中にフォルダが変更されました（{selected}）")

    # 数値のキーが文字列になり、別の項目と重なる場合も原本を守る。
    value = read_for_save(text, array=array)
    if validate is not None:
        validate(value)
    del value
    check_folder()
    # 以降の一時ファイル、交換、失敗時の片付けは、最初に選んだ実体側で行う。
    path = parent / path.name
    payload = (text if lf else text.replace("\n", os.linesep)).encode("utf8")
    original = None
    if before is not None and sys.platform == "darwin":
        if save_state(path) != before:
            raise ValueError(f"保存前にファイルが変更されました（{path}）")
        original = read_saved_bytes(path, label="保存前のファイル")
    temp = None
    placed = None
    written = False
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf8",
                                         newline="\n" if lf else None) as f:
            owner = os.fstat(f.fileno())
            temp = Path(f.name)
            f.write(text)
            f.flush()
            owner = os.fstat(f.fileno())       # exFAT・FATは、空のファイルに書くと識別番号が変わる
            if before is not None and os.name != "nt":
                os.fchmod(f.fileno(), before[-1] & 0o777)
            written = True
            os.fsync(f.fileno())
        ready = save_state(temp)
        if ready is None or ready[:2] != (owner.st_dev, owner.st_ino) or not _same_json(temp, ready, payload):
            raise ValueError(f"一時ファイルの内容が違います。元の保存を残しました（{temp}）")
        if save_state(path) != before or save_state(temp) != ready:
            raise ValueError(f"保存中にファイルが変更されました（{path}）")
        check_folder()
        if sys.platform == "darwin":
            _rename_mac(temp, path, swap=before is not None)
            moved, temp = temp, None  # 交換後の一時名には原本がある。自動で消さない。
            placed = _finish_mac(moved, path, ready, payload, before, original)
        elif before is not None:
            os.replace(temp, path)
        elif os.name == "nt":
            temp.rename(path)
        else:
            path.hardlink_to(temp)  # 初回保存の直前に作られた同名ファイルも残す。
    except OSError as error:
        if temp is not None:
            failed, temp = temp, None
            try:
                _cleanup_temp(failed, owner, payload, written=written)
            except (OSError, ValueError) as cleanup:
                raise OSError(f"{error}。一時ファイルを確認できません（{failed}、{cleanup}）") from error
            if os.path.lexists(failed):
                raise OSError(f"{error}。一時ファイルを残しました（{failed}）") from error
        raise
    finally:
        if temp is not None:
            _cleanup_temp(temp, owner, payload, written=written)
    # 確定後は巻き戻さず、画面で選んだ場所が替わっていれば書き込んだ場所を伝える。
    try:
        check_folder()
    except (OSError, ValueError) as error:
        raise ValueError(f"保存後にフォルダを確認できません。保存時の場所を確認してください（{path}）") from error
    # 原本の片付けやフォルダの照合中に、別の窓の保存が確定することがある。
    if placed is not None:
        try:
            current = save_state(path)
        except (OSError, ValueError) as error:
            raise ValueError(f"保存後のファイルを確認できません（{path}、{error}）") from error
        if current != placed:
            raise ValueError(f"保存後にファイルが移動または変更されました。再読込してください（{path}）")
    return text


@dataclass(frozen=True)
class Display:
    size: tuple = (1280, 720)
    quality: str = "high"
    vsync: bool = True
    fullscreen: bool = False
    limit: int = 0
    ss: int = 2
    disable: tuple = ()
    distance: float = 0.
    leaf_lod: float = 0.
    occlusion: bool = False
    texture_max: int = 0
    toon: dict = field(default_factory=dict)
    real: dict = field(default_factory=dict)
    upscale: str = "native"
    scale: int = 100
    sharpness: float = .5
    target: int = 0
    temporal: str = "off"
    api: str = "dx11"
    queue_limit: bool = True
    reflex: bool = False

    def __post_init__(self):
        if type(self.queue_limit) is not bool or type(self.reflex) is not bool:
            raise ValueError("queue_limit と reflex は真偽値です")
        if (not isinstance(self.size, (list, tuple)) or len(self.size) != 2 or
                any(type(x) is not int or not 64 <= x <= 8192 for x in self.size)
                or self.size[0]*self.size[1] > 4096*2160):
            raise ValueError("出力は各辺64〜8192、面積は4096×2160以内です")
        if self.quality not in LEVELS or type(self.vsync) is not bool or type(self.fullscreen) is not bool:
            raise ValueError("画質または画面設定が不正です")
        if type(self.limit) is not int or (self.limit != 0 and not 24 <= self.limit <= 500):
            raise ValueError("fps上限は0（解除）または24〜500です")
        if type(self.ss) is not int or self.ss not in (1, 2):
            raise ValueError("描画倍率は1か2です")
        if self.api not in ("dx11","dx12"): raise ValueError("描画APIが不正です")
        if self.upscale not in ("native","linear","fsr1","dlss","dlaa","fsr3") or type(self.scale) is not int or not 50<=self.scale<=100:
            raise ValueError("拡大方式と内部解像度（50〜100%）を確認してください")
        if type(self.sharpness) not in (int,float) or not 0<=self.sharpness<=1:
            raise ValueError("鮮鋭化は0〜1です")
        if type(self.target) is not int or (self.target and not 24<=self.target<=240):
            raise ValueError("動的解像度の目標は0または24〜240fpsです")
        if self.temporal not in ("off","motion","taa"):
            raise ValueError("時間方向の処理は off / motion / taa です")
        if self.upscale=="fsr3" and (self.api!="dx12" or self.temporal!="off" or self.target):
            raise ValueError("FSR 3.1の試験はDX12・固定解像度・TAAなしです")
        if self.upscale in ("dlss","dlaa"):
            if self.api!="dx11": raise ValueError("NGXはDX11用です")
            if self.target or self.temporal!="off": raise ValueError("DLSS・DLAAは固定解像度で単独指定してください")
            if self.scale not in ((50,67) if self.upscale=="dlss" else (100,)):
                raise ValueError("DLSS は50か67、DLAA は100を指定してください")
        if self.upscale=="native" and (self.scale!=100 or self.target):
            raise ValueError("低解像度描画には --upscale linear または fsr1 を指定してください")
        for x in (self.distance,self.leaf_lod):
            if type(x) not in (int,float) or not (x == 0 or 1 <= x <= 1500):
                raise ValueError("背景距離と葉のLODは0または1〜1500mです")
        if type(self.occlusion) is not bool or type(self.texture_max) is not int or self.texture_max not in (0,256,512,1024,2048,4096):
            raise ValueError("遮蔽またはテクスチャ上限が不正です")
        if not isinstance(self.disable, (list, tuple)) or any(x not in EFFECTS for x in self.disable):
            raise ValueError("無効にする効果が不正です")
        object.__setattr__(self, "size", tuple(self.size))
        object.__setattr__(self, "disable", tuple(self.disable))
        for config in (self.toon,self.real):
            if not isinstance(config,dict): raise ValueError("画面効果は辞書で指定します")
            for k,v in config.items():
                if k=="sort_alpha" and type(v) is bool: continue
                if k=="lamp_shadows" and type(v) is not int: raise ValueError("影の個数は整数です")
                if k not in RANGES or type(v) not in (int,float) or not RANGES[k][0]<=v<=RANGES[k][1]:
                    raise ValueError(f"画面効果の指定が不正です {k}={v}")

    def render(self, look):
        disabled = EFFECTS if self.quality == "low" else self.disable if self.quality == "custom" else ()
        ss = self.ss if self.quality == "custom" else 2 if self.quality == "high" else 1
        effect = {"toon":self.toon,"real":self.real}.get(look["preset"], {})
        opts = dict(distance=self.distance, leaf_lod=self.leaf_lod, upscale=self.upscale, temporal=self.temporal,
                    scale=self.scale, sharpness=self.sharpness)
        return look | effect | dict.fromkeys(disabled, 0.) | opts, ss if self.upscale=="native" and self.temporal=="off" else 1

    def write(self, path):
        path = Path(path)
        folder = _save_folder(path)
        before = save_state(path)
        # frozen でも効果の辞書は変更できる。保存する写しを初期化時と同じ条件で検査する。
        data = asdict(replace(self, toon=self.toon.copy(), real=self.real.copy()))
        if before is not None:
            old = read_saved_json(path)
            if old.keys() - data.keys():
                raise ValueError(f"別の作品か未対応の画面設定です。元のファイルを確認してください（{path}）")
            # 既知の設定値の範囲外は初期化できる。未対応の効果は上書きで失わない。
            for mode in ("toon", "real"):
                effects = old.get(mode, {})
                if not isinstance(effects, dict) or effects.keys() - RANGES.keys() - {"sort_alpha"}:
                    raise ValueError(f"未対応の画面効果があります。{mode} を確認してください（{path}）")
            disabled = old.get("disable", [])
            if not isinstance(disabled, list) or any(key not in EFFECTS for key in disabled):
                raise ValueError(f"無効にする効果の指定を確認してください（{path}）")
        save_json(path, data, before, indent=2, folder=folder)

    @classmethod
    def read(cls, path):
        try:
            return cls(**read_saved_json(Path(path)))
        except FileNotFoundError:
            return default()
        except (OSError, TypeError, ValueError) as e:
            print(f"画面設定を読み込めないので既定値を使います（{e}）", file=sys.stderr)
            return default()


def default():
    """保存した画面設定が無いときの既定。macOS は、縦横2倍で描くと写実が毎秒19コマまで落ちる（M1 Pro）ので、標準の画質で60コマを保つ"""
    return Display(quality="standard", upscale="fsr1", scale=100, target=60) if sys.platform == "darwin" else Display()


def arguments(p):
    from argparse import BooleanOptionalAction
    p.add_argument("--size", type=int, nargs=2, metavar=("幅", "高さ"))
    p.add_argument("--quality", choices=LEVELS)
    p.add_argument("--vsync", action=BooleanOptionalAction)
    p.add_argument("--queue-limit", action=BooleanOptionalAction, help="垂直同期時、入力前の未表示分を2枚までにする")
    p.add_argument("--reflex", action=BooleanOptionalAction, help="NVIDIA低遅延モードを試す（NVAPI入り開発版）")
    p.add_argument("--fullscreen", action=BooleanOptionalAction, help="モニター全体を使う枠なし表示")
    p.add_argument("--limit", type=int, help="fps上限。0で解除")
    p.add_argument("--ss", type=int, choices=(1, 2), help="個別設定の描画倍率")
    p.add_argument("--disable", nargs="*", choices=EFFECTS, help="個別設定で切る効果。空指定で解除")
    p.add_argument("--save-display", action="store_true", help="起動に成功したら画面設定を保存")
    p.add_argument("--reset-display", action="store_true", help="保存した設定を既定に戻す")
    p.add_argument("--stats", action="store_true", help="終了時に時間の分布を出す")
    p.add_argument("--api", choices=("dx11","dx12"), help="起動時のAPI。dx12はD3D11On12による試験用")
    p.add_argument("--upscale", choices=("native","linear","fsr1","dlss","dlaa","fsr3"), help="描画方式。DLSS・DLAAはNGX対応ビルド用、FSR 3.1は試験用")
    p.add_argument("--scale", type=int, help="内部解像度の辺の倍率 50〜100%%")
    p.add_argument("--sharpness", type=float, help="FSR 1の鮮鋭化 0〜1")
    p.add_argument("--target", type=int, help="動的解像度の目標fps。0で固定")
    p.add_argument("--temporal", choices=("off","motion","taa"), help="時間方向の処理。等倍入力で実行")
    for mode in ("toon","real"):
        p.add_argument("--"+mode, type=json.loads, metavar="JSON", help="画面効果を方式別に指定")
    p.add_argument("--distance", type=float, help="自然物の描画距離 m（0で制限なし）")
    p.add_argument("--leaf-lod", type=float, help="個々の葉を省略し樹冠を残す距離 m")
    p.add_argument("--occlusion", action=BooleanOptionalAction, help="壁の後ろに収まる背景を省略")
    p.add_argument("--texture-max", type=int, help="読込時の画像の長辺上限 256〜4096の2の累乗、0で制限なし")


def options(a, folder):
    path = folder / "play.display.json"
    cfg = default() if a.reset_display else Display.read(path)
    values = {k:v for k,v in vars(a).items() if k in vars(cfg) and v is not None}
    if cfg == default() and values.keys() & {"quality","ss","disable","upscale","scale","target","temporal","api"}:
        cfg = Display()     # 画質を自分で決めたときは、指定した物だけを効かせる
    if values.get("upscale") in ("dlss","dlaa","fsr3"):
        values.setdefault("api","dx12" if values["upscale"]=="fsr3" else "dx11")
        values.setdefault("temporal","off")
        values.setdefault("target",0)
        values.setdefault("scale",100 if values["upscale"]=="dlaa" else 67)
    elif values.get("upscale")=="native":
        values.setdefault("scale",100)
        values.setdefault("target",0)
    elif values.get("upscale") and cfg.upscale in ("native","dlaa"):
        values.setdefault("scale",67)
    if "ss" in values or "disable" in values:
        if values.get("quality", "custom") != "custom":
            raise ValueError("--ss / --disable は --quality custom 用です")
        values["quality"] = "custom"
    return replace(cfg, **values), path


def adapter(d):
    name=ctypes.create_unicode_buffer(128)
    vendor=d.hr_adapter(name)
    return dict(gpu=name.value,vendor=vendor,api="SDL_GPU (Vulkan)" if hasattr(d,"hg_info") else "D3D11On12" if d.hr_backend(-1)==12 else "DX11")


def native(cfg):
    return replace(cfg,upscale="native",scale=100,target=0,temporal="off")


class Resolution:
    """描画時間が予算から外れたときだけ、24標本ごとに一段変更。"""
    def __init__(self, cfg):
        self.percent = cfg.scale
        self.max = cfg.scale
        self.target = cfg.target
        self.samples = []
        self.seen, self.held = {}, 0.
        self.slow, self.calm, self.wait, self.trial = 0, 0., 4000., False
        self.eased, self.raised = 0., False

    def update(self, ms, wall=False):
        """wall：GPUの時間でなく、コマの間隔。CPUや画面の周期の分も入る"""
        if not self.target or ms<=0: return
        self.samples.append(ms)
        if len(self.samples)<24: return
        middle, span = float(np.median(self.samples)), sum(self.samples)
        ratio = middle*self.target/1000
        self.samples.clear()
        if wall: return self._wall(middle, ratio, span)
        if ratio>1.08: self.percent = max(50,self.percent-5)
        elif ratio<.78: self.percent = min(self.max,self.percent+5)

    def _wall(self, ms, ratio, span):
        """垂直同期では、余裕があっても間隔は画面の周期より縮まない。間に合う状態が続いたら一段上げて試し、
        間に合わなければ戻す。上げた後にまた下げるたびに、次に試すまでの時間を倍にする（4秒から2分まで）。
        下限まで下げても届かなければ、下限と1割も違わない中でいちばん細かい解像度へ戻し、重くなるか、
        間に合う時間が合わせて1分になるまで保つ。"""
        if ratio<=1.08:
            self.seen, self.slow = {}, 0
            self.eased += span
            if self.eased>=60000: self.held = 0.
            self.calm += span
            if self.calm<self.wait*(.25 if ratio<.78 else 1): return
            if self.calm>=self.wait and (self.trial or self.percent==self.max): self.wait = 4000.      # 上げた所で保てた
            if self.percent<self.max: self.percent, self.held, self.trial, self.raised = min(self.max,self.percent+5), 0., True, True
            else: self.trial = False
            self.calm = 0.
            return
        self.calm = 0.
        if self.held:
            if ms<=self.held*1.15: return
            self.seen, self.held = {}, 0.
        self.seen[self.percent] = ms
        self.slow += 1
        if not self.trial and self.slow<2: return      # 短いつかえでは下げない
        if self.raised: self.wait, self.raised = min(self.wait*2,120000.), False
        if self.trial: self.percent, self.trial, self.slow = max(50,self.percent-5), False, 0; return
        if self.percent>50: self.percent = max(50,self.percent-5); return
        self.percent = max(p for p,v in self.seen.items() if v<=ms*1.1)
        self.seen, self.held, self.eased = {}, self.seen[self.percent], 0.


class DisplayQueue:
    """入力前にDXGIの送信番号と表示番号の差を確認。時間切れ時は入力を優先する。"""
    def __init__(self,d):
        self.d=d
        self.able=hasattr(d,"hw_timeline")  # SDL_GPU の描画（Linux・macOS）には無い。待ちはSDLの窓の側で入る
        self.data=(ctypes.c_int64*5)()
        self.resume=0.
        self.stalled=None
        self.timeouts=self.unavailable=self.waited=self.checked=0
        self.max_pending=0
        # 別のGPUにつながった画面では、表示番号が何枚も遅れて届く。待っても減らないので、続いたら休む。
        self.trouble=self.off=0.
        self.pause=1.
        self.rested=0

    def wait(self,depth=2,observe=None):
        if not self.able:
            self.unavailable+=1
            return
        start=time.perf_counter()
        if start<self.off:
            self.rested+=1
            if observe and self.d.hw_timeline(self.data)==1:observe(self.data)
            return
        while True:
            if self.d.hw_timeline(self.data)!=1:
                self.unavailable+=1
                return
            last,shown=self.data[:2]
            if observe:observe(self.data)
            if start<self.resume and self.stalled==shown:return
            self.stalled=None
            pending=(last-shown)&0xffffffff
            if pending>0x7fffffff:  # 番号がリセットされた
                self.unavailable+=1
                return
            if pending<=depth:
                self.checked+=1
                self.trouble=max(0.,self.trouble-.02)
                if not self.trouble:self.pause=1.
                self.max_pending=max(self.max_pending,pending)
                return
            now=time.perf_counter()
            if now-start>=.05:
                self.timeouts+=1
                self.trouble+=1
                if self.trouble>=3:
                    self.trouble=2.  # 休んだ後も1回で再び休む
                    self.off=now+self.pause
                    self.pause=min(self.pause*2,60.)
                self.stalled=shown
                self.resume=now+.5
                return
            self.waited+=1
            time.sleep(.001)

    def report(self):
        return dict(checked=self.checked,max_pending=self.max_pending,sleeps=self.waited,
                    timeouts=self.timeouts,unavailable=self.unavailable,rested=self.rested)


class Reflex:
    """非対応やドライバーエラー時は表示待ち制御だけを残す。"""
    def __init__(self,d):
        self.d=d
        self.active=False
        self.error=0

    def _check(self,rc):
        if rc:
            self.error=rc
            self.close()
            reason="開発用NVAPIなし" if rc==-10001 else f"NVAPI {rc}"
            print(f"Reflexを解除して続行（{reason}）",file=sys.stderr)

    def begin(self,requested,generated=False):
        if not requested:
            self.close()
            return
        if self.error:return
        if not self.active:
            self.frames=0
            rc=self.d.hw_reflex_mode(2 if generated else 1)
            self.active=rc==0
            self._check(rc)
        if self.active:
            self._check(self.d.hw_reflex_begin())
            self.frames+=1

    def render(self):
        if self.active:self._check(self.d.hw_reflex_render())

    def report(self):
        result=dict(active=self.active,error=self.error)
        if not self.active:return result
        status=(ctypes.c_int64*5)()
        frames=(ctypes.c_int64*(64*9))()
        rc=self.d.hw_reflex_status(status,frames)
        if rc:return dict(result,status_error=rc)
        low,game,interval,last,latency_error=status
        records=np.ctypeslib.as_array(frames).reshape(64,9)
        # 前回の窓・別の方式のマーカーを含めない。
        ids=records[:,0]
        valid=(ids>last-self.frames)&(ids<=last)&(records[:,1:8]>0).all(1)
        valid&=(np.diff(records[:,1:8],axis=1)>=0).all(1)
        return dict(result,low_latency=bool(low),game_sleep=bool(game),interval_us=interval,
                    latency_error=latency_error,marked=int(valid.sum()),
                    gpu_end=int((valid & (records[:,8]>=records[:,2])).sum()))

    def close(self):
        if self.active:
            rc=self.d.hw_reflex_mode(0)
            self.active=False
            if rc and not self.error:self.error=rc


class FrameStats:
    """直近600コマ。Present復帰間隔と、DXGIが報告した表示更新数を区別する。"""
    def __init__(self, d):
        self.d = d
        self.clock = not hasattr(d, "hg_info")     # SDL_GPU の描画（Linux・macOS）は、GPUの時間を返さない
        self.recent = deque(maxlen=8)
        self.data = defaultdict(lambda: deque(maxlen=600))
        self.gpu = (ctypes.c_float*4)()
        self.counters = (ctypes.c_uint*2)()
        self.scene = (ctypes.c_uint64*6)()
        self.previous = self.refresh = None
        d.hr_play_time(1, None)

    def record(self, begin, draw, submit, end, resolution):
        a = self.data
        a["update_ms"].append((draw-begin)*1000)
        a["submit_ms"].append((submit-draw)*1000)
        a["present_wait_ms"].append((end-submit)*1000)
        if self.previous is not None:
            interval = (end-self.previous)*1000
            a["present_interval_ms"].append(interval)
            # 間隔で代える。送信後の待ちが短いコマはCPUの側が詰まっていて、解像度を下げても速くならない。
            # 垂直同期では、間に合うコマと1回遅れるコマが混ざるので、近い8コマの平均で見る。
            if not self.clock and (end-submit)*1000 > .25*interval:
                self.recent.append(interval)
                resolution.update(sum(self.recent)/len(self.recent), wall=True)
        self.previous = end
        if self.d.hr_view_stats(self.scene):
            for key, value in zip(("groups","distance_skips","lod_skips","occluded","triangles","local_bytes"),self.scene):
                if key != "local_bytes" or value:
                    a[key].append(value)
        if self.d.hr_play_time(1, self.gpu):
            for key, v in zip(("shadow", "geometry", "lighting", "finish"), self.gpu):
                a["gpu_"+key+"_ms"].append(v)
            a["gpu_ms"].append(sum(self.gpu))
            resolution.update(sum(self.gpu))
        if self.d.hw_stats(self.counters):
            count, refresh = self.counters
            if self.refresh and count == self.refresh[0]+1 and refresh >= self.refresh[1]:
                a["display_refreshes"].append(refresh-self.refresh[1])
            self.refresh = count, refresh
        else:
            self.refresh = None

    def report(self):
        return {k:dict(n=len(v), maximum=float(max(v)), **dict(zip(("median","p95","p99"),
                    np.percentile(v, [50,95,99]).round(4).tolist()))) if v else None
                for k,v in (self.data | {x:self.data.get(x) for x in
                    ("gpu_ms","present_interval_ms","display_refreshes","local_bytes")}).items()}


def reduce_texture(a, limit, color):
    """長辺が収まるまで面積平均。色画像は線形光、法線と粗さは値のまま。"""
    decode = np.arange(256, dtype=np.float32)/255
    decode = np.where(decode <= .04045, decode/12.92, ((decode+.055)/1.055)**2.4)
    a = a[..., :3]
    while max(a.shape[:2]) > limit:
        h,w = a.shape[:2]
        x = np.pad(a, ((0,h%2),(0,w%2),(0,0)), mode="edge")
        b = np.zeros(((h+1)//2,(w+1)//2,3),np.float32)
        for i in range(2):
            for j in range(2):
                v = x[i::2,j::2]
                b += decode[v] if color else v
        b *= .25
        if color: b = 255*np.where(b <= .0031308, b*12.92, 1.055*b**(1/2.4)-.055)
        a = np.rint(b).astype(np.uint8)
    return a


def scenery(world):
    """距離制限時のみ、動かない樹木・岩を配置ごとに分ける。樹冠と幹を一緒に切り替える。"""
    from .core.geom import Part
    spans = defaultdict(list)
    moving = {name for obj in world.tracked for name,_,_ in obj["spans"]}
    for obj in world.objects:
        if obj["type"] in ("tree","cherry","pine","rock"):
            for name,lo,hi in obj["spans"]:
                if name not in moving: spans[name].append((lo,hi))
    for p in world.parts:
        runs = sorted(spans[p.name])
        if not runs or runs[0][0] or runs[-1][1]!=len(p.V) or any(a[1]!=b[0] for a,b in zip(runs,runs[1:])):
            yield p
            continue
        ids = np.searchsorted([b for a,b in runs],p.T[:,0],side="right")
        order = np.argsort(ids,kind="stable")
        faces = np.split(order,np.cumsum(np.bincount(ids,minlength=len(runs)))[:-1])
        for (lo,hi),idx in zip(runs,faces):
            if not len(idx): continue
            t = p.T[idx]-lo
            if t.min()<0 or t.max()>=hi-lo: raise ValueError("配置をまたぐ三角形です")
            args = {k:getattr(p,k)[lo:hi] for k in ("uv","col","ink","wind","N","solid_xyz")
                    if getattr(p,k) is not None}
            if p.weld is not None: args["weld"]=p.weld[lo:hi]-lo
            yield Part(f"{p.name}@{lo}",p.V[lo:hi],t,p.mats,p.mat[idx],**args)


def blockers(world):
    """動かない不透明な建物の大きな面だけを使う。穴や窓を箱でふさがない。"""
    moving = {name for obj in world.tracked for name,_,_ in obj["spans"]}
    candidates = []
    for p in world.parts:
        if p.name in moving or p.W or p.wind is not None: continue
        if p.name in ("world.ground","world.far","world.rock","world.grass"): continue
        if p.name in {name for name,_ in world._move}: continue
        opaque = np.array([m.visible and m.alpha == 1 and m.role in ("world","metal") for m in p.mats])
        which = np.flatnonzero(opaque[p.mat])
        if not len(which): continue
        t = p.V[p.T[which]]
        area = np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)
        for i in np.argsort(-area)[:64]:
            if area[i] < 2: break
            candidates.append((area[i], np.r_[t[i].ravel(),float(p.mats[p.mat[which[i]]].double)]))
    top = sorted(candidates,key=lambda x:-x[0])[:64]
    return np.array([v for _,v in top],np.float32).reshape(-1,10)


_pacing = local()


def pace(last, limit):
    """sleep の小さい超過だけ次の待ち時間から引く。処理落ちを連続描画で取り戻さない。"""
    now = time.perf_counter()
    if not limit:
        _pacing.previous = None
        return now
    period = 1/limit
    deadline = last + period
    prev = getattr(_pacing, "previous", None)
    if prev and prev[0] == limit and 0 <= last-prev[1] < min(.002, period*.25):
        deadline -= min(max(last-prev[2], 0.), period*.20)
    if deadline > now:
        time.sleep(deadline-now)
        now = time.perf_counter()
    else:
        deadline = now
    _pacing.previous = limit, now, deadline
    return now
