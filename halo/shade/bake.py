# Copyright (c) 2026 Lida
"""画像を使わない立体材質の断面、または石畳の構造をPBR画像へ展開する。"""
import ctypes
from io import BytesIO
import json
import re
from pathlib import Path
import numpy as np
from ..core.geom import Material, lin, ptr, ROOT
from . import generated
from .solid import Solid, LAYERED
from ..core.gpu import lack

COLORS = dict(wood="#bd8655", rock="#989591", bark="#805140", soil="#8d6748",
              cloth="#5584a2", leather="#944928", velvet="#892445", metal="#d3b36f",
              terrain="#ffffff", snow="#ffffff", ice="#ffffff")
PLANES = ("xy", "yz", "xz")
FILES = ("albedo", "normal", "roughness", "metallic", "height")


def _byte(v):
    return np.rint(np.clip(v,0,1)*255).astype(np.uint8)


def sample(solid, size, span, plane="xy", depth=0., color=None, renderer=None, **properties):
    """一辺 span m、面に垂直な軸の座標 depth m。高さだけは符号付きmで返す。"""
    from ..core.render import Renderer
    if not isinstance(solid,Solid) or type(size) is not int or not 32 <= size <= 4096:
        raise ValueError("一辺は32〜4096画素です")
    if not .001 <= span <= 600 or not -600 <= depth <= 600 or plane not in PLANES:
        raise ValueError("幅は0.001〜600 m、断面はxy・yz・xz、位置は±600 mまでです")
    kind = solid.kind
    if color is None: color = COLORS[kind]
    if not isinstance(color,str) or not re.fullmatch(r"#[0-9a-fA-F]{6}",color):
        raise ValueError("色は #RRGGBB で指定してください")
    role = "metal" if kind=="metal" else "cloth" if kind in ("cloth","leather","velvet") else "world"
    for key,v in properties.items():
        if key not in ("rough","metal","fuzz") or type(v) not in (float,int) or not 0<=v<=(2 if key=="fuzz" else 1):
            raise ValueError(f"材質の {key} が不正です")
    m = Material(kind,lin(color),role,solid=solid,**properties)
    r = renderer or Renderer()
    r._bind()
    if not hasattr(r.d,"hr_bake"): raise RuntimeError(lack("材質の画像への書き出し", "engine/build.cmd で描画DLLを更新してください"))
    r.d.hr_bake.argtypes = [ctypes.c_int]*2 + [ctypes.c_float]*2 + [ctypes.c_int] + [ctypes.c_void_p]*2
    a = np.empty((size,size,4),np.float32)
    n = np.empty_like(a)
    if not r.d.hr_bake(r._m(m),size,span,depth,PLANES.index(plane),ptr(a),ptr(n)):
        raise RuntimeError(r._err())
    if not np.isfinite(a).all() or not np.isfinite(n).all(): raise RuntimeError("材質の計算に非有限値があります")
    # 色だけを sRGB へ。法線の赤・緑は mapped() の左上原点UVに合わせる。
    rgb = np.empty((size,size,3),np.uint8)
    normal = np.empty_like(rgb)
    for k in range(3):
        x = np.maximum(a[:,:,k],0)
        rgb[:,:,k] = _byte(np.where(x<=.0031308, x*12.92, 1.055*x**(1/2.4)-.055))
    normal[:,:,:2] = _byte(.5-.5*n[:,:,:2])
    normal[:,:,2] = _byte(.5+.5*np.sqrt(np.maximum(0,1-n[:,:,0]**2-n[:,:,1]**2)))
    return dict(albedo=rgb,normal=normal,roughness=_byte(n[:,:,2]),metallic=_byte(n[:,:,3]),height=a[:,:,3].copy())


def export(source, folder, size=1024, seed=None, span=None, plane=None, depth=None, color=None, options=None,
           *, disk=None, use_cache=True):
    """素材名、material辞書のJSON、estimateの結果、または.trace から5枚を作る。"""
    from PIL import Image, __version__ as pillow
    path, folder = Path(source), Path(folder)
    if type(size) is not int or not 32<=size<=4096:
        raise ValueError("一辺は32〜4096画素です")
    if seed is not None and (type(seed) is not int or not 0<=seed<=999999):
        raise ValueError("種は0〜999999の整数です")
    meta = dict(size=size, normal="LidaHaloEngine UV", albedo="sRGB", files=[k+".png" for k in FILES])
    deps = [Path(__file__)]
    key = [size,np.__version__,pillow]
    if path.suffix.lower()==".trace":
        from . import paving
        if any(x is not None for x in (span,plane,depth,color,options)):
            raise ValueError("石畳の展開に指定できるのは一辺の画素数と種です")
        data = paving.load(path)
        seed = 1 if seed is None else seed
        key.extend(("trace",data,seed,paving.cv2.__version__))
        deps.append(Path(paving.__file__))
        meta.update(kind="paving",stones=len(data["stones"]),seed=seed,height_unit="relative")
        def make_maps():
            return paving.bake(data,size,seed)
    else:
        config, props = {}, {}
        if path.suffix.lower()==".json":
            data = json.loads(path.read_text("utf-8-sig"))
            key.extend(("json",data))
            if isinstance(data,dict) and "suggestion" in data: data = data["suggestion"]
            if not isinstance(data,dict): raise ValueError("材質候補が未決定です")
            data = data.get("material",data)
            if not isinstance(data,dict) or not isinstance(data.get("solid"),dict):
                raise ValueError("JSONに solid を含む材質が必要です")
            config.update(data["solid"])
            if color is None: color = data.get("color")
            props = {k:data[k] for k in ("rough","metal","fuzz") if k in data}
        else: config["kind"] = str(source)
        if options is not None:
            if not isinstance(options,dict) or "kind" in options: raise ValueError("材質の設定は種類を除く辞書です")
            config.update(options)
        if seed is not None: config["seed"] = seed
        try: solid = Solid(**config)
        except TypeError as e: raise ValueError(f"材質の指定を確認してください。{e}") from e
        if span is None: span = .12 if solid.kind in ("cloth","leather","velvet","metal") else 1.
        if plane is None: plane = "xz" if solid.kind=="bark" else "xy"
        if depth is None: depth = 0.
        key.extend(("solid",vars(solid),span,plane,depth,color,props))
        deps.extend(ROOT/p for p in ("halo/shade/solid.py","halo/core/render.py","halo/core/geom.py",
                                    "halo/core/coords.py","engine/shaders.hlsl","bin/halo_core.dll"))
        meta.update(kind=solid.kind,solid=vars(solid),span_m=span,plane=plane,depth_m=depth,
                    color=color or COLORS[solid.kind],**props)
        if solid.kind in LAYERED: meta["color"] = "層ごとの生成色"
        def make_maps():
            with generated.GPU:
                maps = sample(solid,size,span,plane,depth,color,**props)
            h = maps["height"]
            lo, hi = float(h.min()),float(h.max())
            maps["height"] = np.rint((h-lo)/max(hi-lo,1e-12)*65535).astype(np.uint16)
            meta["height_range_m"] = [lo,hi]
            return maps
    def encode():
        maps = make_maps()
        chunks = []
        for k in FILES:
            buf = BytesIO()
            Image.fromarray(maps.pop(k)).save(buf,format="PNG")
            chunks.append(buf.getvalue())
        chunks.append(json.dumps(meta,ensure_ascii=False,indent=2).encode("utf8"))
        return tuple(chunks)
    chunks, status = generated.generate("shade.bake",key,deps,len(FILES)+1,encode,disk=disk,
                                        use_cache=use_cache,pin=path.suffix.lower()!=".trace")
    generated.publish(folder,(*meta["files"],"maps.json"),chunks,disk if use_cache else False)
    return dict(folder=str(folder),cache=status,**json.loads(chunks[-1]))


def material(name, folder):
    """ベイクした画像をエンジンのUV材質に戻す。高さは形の変形には使わない。"""
    from PIL import Image
    def read(k,mode):
        with Image.open(Path(folder)/(k+".png")) as im:
            if not 32<=im.width<=4096 or im.width!=im.height: raise ValueError("ベイク画像の寸法が不正です")
            return np.asarray(im.convert(mode),np.uint8)
    color, normal = read("albedo","RGB"), read("normal","RGB")
    r, m = read("roughness","L"),read("metallic","L")
    ao = read("ao","L") if (Path(folder)/"ao.png").is_file() else np.full_like(r,255)
    if not color.shape==normal.shape or not color.shape[:2]==r.shape==m.shape==ao.shape:
        raise ValueError("材質マップの解像度がそろっていません")
    return Material(name,(1.,1.,1.),"world",texture=color,normal=normal,rough=1.,metal=1.,
                    orm=np.stack([ao,r,m],axis=2))
