# Copyright (c) 2026 Lida
"""目地が続いて見える正対画像から、石ごとの輪郭・代表色・粒の振幅を保存する。"""
import json
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from . import generated

FORMAT = "halo.paving/1"
_UNIT = 65535
_MAX_BYTES = 8 << 20


def _validate(data):
    def check(ok):
        if not ok:
            raise ValueError("石畳の構造データが不正です")

    def integer(n, high, low=0):
        return type(n) is int and low <= n <= high

    def vector(v, length, high, low=0):
        return type(v) is list and len(v) == length and all(integer(n, high, low) for n in v)

    check(type(data) is dict and data.keys() == {"format","source","joint","stones"})
    check(data["format"] == FORMAT and vector(data["source"], 2, 65535, 32))
    stones = data["stones"]
    check(type(stones) is list and 1 <= len(stones) <= 4096)
    for i, item in enumerate([data["joint"], *stones]):
        keys = {"color", "grain", "outline"} if i else {"color", "grain"}
        check(type(item) is dict and item.keys() == keys)
        check(vector(item["color"],3,255) and integer(item["grain"],255))
        if i:
            p = item["outline"]
            check(type(p) is list and 3 <= len(p) <= 64)
            check(all(vector(pt,2,_UNIT) for pt in p))
            check(cv2.contourArea(np.asarray(p,np.int32)) > 0)
    return data


def save(path, data):
    """UTF-8 の JSON。各頂点は左右・上下それぞれを 0〜65535 とした整数。"""
    generated.atomic(Path(path), (json.dumps(_validate(data), separators=(",", ":")).encode("utf8"),))


def load(path):
    with Path(path).open("rb") as f:
        raw = f.read(_MAX_BYTES + 1)
    if len(raw) > _MAX_BYTES:
        raise ValueError("石畳データが大きすぎます")
    return _validate(json.loads(raw.decode("utf8")))


def _disk(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*r+1,2*r+1))


def _separate(gray):
    # 明暗両方の目地を試す。局所差は石ごとの色差に、全体の閾値は太い目地に強い。
    n = min(gray.shape)
    smooth = cv2.GaussianBlur(gray, (3,3), 0)
    kernel = _disk(max(3,round(n*.005)))
    opening = _disk(max(1,round(n*.007)))
    best, contours, grout = 0., [], None
    for field in (smooth, 255-smooth):
        ridge = cv2.morphologyEx(field, cv2.MORPH_BLACKHAT, kernel)
        _, global_mask = cv2.threshold(field,0,255,cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        cutoff = max(6, 3*np.median(ridge) + 2)
        for mask in ((ridge < cutoff).astype(np.uint8)*255, global_mask):
            opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, opening)
            found = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
            kept, score = [], 0.
            for p in found:
                area = cv2.contourArea(p)
                if max(12,gray.size*.0002) < area < gray.size*.35:
                    solidity = area / cv2.contourArea(cv2.convexHull(p))
                    if solidity > .67:
                        kept.append(p)
                        score += area * solidity**3
            # 目地の明度差が無い一様な砂目などを棄却。
            if len(kept) >= 3 and score > max(best, gray.size*.24):
                dark = mask == 0
                if dark.any() and field[~dark].mean() - field[dark].mean() >= 7:
                    # 見切れや縁の混色が入らないように、目地の中心の色を使う。
                    center = cv2.erode(dark.astype(np.uint8), _disk(1)) != 0
                    best, contours = score, kept
                    grout = center if center.sum() >= 32 else dark
    if not contours:
        raise ValueError("目地を分離できません。石が3個以上あり、目地の明暗差がある正対画像を使ってください")
    return contours, grout


def _finish(pixels):
    rgb = np.median(pixels,axis=0)
    grain = np.median(np.abs((pixels.astype(np.float32)-rgb).mean(axis=1))) * 1.4826
    return dict(color=rgb.round().astype(int).tolist(), grain=round(float(grain)))


def trace(image, *, disk=None, use_cache=True, return_status=False):
    """パス、PIL画像、RGB uint8配列を読み取る。照明の映り込みは除去しない。"""
    from PIL import __version__ as pillow
    import hashlib
    if isinstance(image,(str,Path)):
        # キーに使った内容から展開。読み取りの途中で元のパスが置き換わっても混ざらない。
        raw = Path(image).read_bytes()
        identity = hashlib.sha256(raw).hexdigest()
        def read():
            with Image.open(BytesIO(raw)) as im:
                return np.asarray(im.convert("RGB"))
    else:
        rgb = np.asarray(image.convert("RGB") if isinstance(image,Image.Image) else image)
        if rgb.ndim!=3 or rgb.shape[2]!=3 or rgb.dtype!=np.uint8:
            raise ValueError("入力は RGB uint8 の画像です")
        identity = rgb
        def read():
            return rgb
    def make():
        return (json.dumps(_trace(read()),separators=(",",":")).encode("utf8"),)
    key = (identity,cv2.__version__,np.__version__,pillow)
    chunks, status = generated.generate("shade.trace",key,[__file__],1,make,disk=disk,use_cache=use_cache)
    data = _validate(json.loads(chunks[0]))
    return (data,status) if return_status else data


def _trace(rgb):
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("入力は RGB uint8 の画像です")
    h,w = rgb.shape[:2]
    if min(w,h)<32 or max(w,h)>65535:
        raise ValueError("幅と高さは32〜65535画素にしてください")
    # 輪郭抽出の解像度を制限。出力は元画像に対して正規化した座標。
    if max(w,h)>2048:
        rgb = cv2.resize(rgb,(max(1,round(w*2048/max(w,h))),max(1,round(h*2048/max(w,h)))),
                         interpolation=cv2.INTER_AREA)
    H,W = rgb.shape[:2]
    if min(H,W)<32:
        raise ValueError("画像が細長すぎます")
    contours, grout = _separate(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY))
    stones = []
    for p in contours:
        eps = max(.65, min(H,W)*.0012)
        while True:
            poly = cv2.approxPolyDP(p,eps,True)
            if len(poly)<=64:
                break
            eps *= 1.5
        if len(poly)<3 or not cv2.contourArea(poly):
            continue
        x,y,a,b = cv2.boundingRect(p)
        mask = np.zeros((b,a),np.uint8)
        cv2.fillPoly(mask,[p],1,offset=(-x,-y))
        item = _finish(rgb[y:y+b,x:x+a][mask>0])
        item["outline"] = np.rint(poly[:,0,:]*(_UNIT/np.array([W-1,H-1]))).astype(int).tolist()
        stones.append(item)
    return _validate(dict(format=FORMAT, source=[w,h], joint=_finish(rgb[grout]), stones=stones))


def bake(data, size, seed=1):
    """正方形への再展開。法線は Halo の接線系。高さは相対値、粗さは描画用の仮定。"""
    _validate(data)
    if type(size) is not int or not 32 <= size <= 4096:
        raise ValueError("出力の一辺は32〜4096画素にしてください")
    # 低解像度では細い目地が途切れやすいため、面積平均してから法線を求める。
    output_size = size
    size *= min(4, max(1, 1024//size))
    rng = np.random.default_rng(seed)
    shape = (size,size)
    index = np.zeros(shape,np.uint16)
    items = [data["joint"], *data["stones"]]
    for i,item in enumerate(data["stones"],1):
        p = np.rint(np.asarray(item["outline"])*((size-1)/_UNIT)).astype(np.int32)
        cv2.fillPoly(index,[p],i)
    # 石の縁だけ丸く落とす。目地と上面では粒の強さと粗さを変える。
    edge = cv2.distanceTransform((index>0).astype(np.uint8),cv2.DIST_L2,5)
    edge = np.minimum(edge / max(1., size*.005), 1.)
    edge *= 2.-edge
    def noise(n):
        return cv2.resize(rng.standard_normal((n,n),dtype=np.float32),shape,interpolation=cv2.INTER_CUBIC)
    grain = np.asarray([min(24,max(2,s["grain"])) for s in items],np.float32)[index]
    # 高さ・うねりは出力解像度を変えても同じ種の同じ並びに保つ。
    lift = rng.uniform(.58,.70,len(items)).astype(np.float32)
    base_height = .12 + edge*lift[index] + .018*noise(25)
    texture = .52*noise(42) + .56*noise(186) + .76*noise(size)
    albedo = np.empty((*shape,3),np.uint8)
    tone = texture*grain - 12.*(1.-edge)*(index>0)
    for c in range(3):
        base = np.asarray([v["color"][c] for v in items],np.uint8)
        albedo[:,:,c] = np.clip(base[index]+tone+.5,0,255)
    del tone
    roughness = np.clip(220.-edge*49.+grain*.95+texture*7.,0,255).astype(np.uint8)
    height = base_height + texture*(.012+.0004*grain)*min(1.,1024./size)
    del base_height, texture, grain, edge, index
    np.clip(height,0,1,out=height)
    if size != output_size:
        size = output_size
        shape = (size,size)
        albedo, roughness, height = [cv2.resize(m,shape,interpolation=cv2.INTER_AREA)
                                     for m in (albedo,roughness,height)]
    dx,dy = [cv2.Sobel(height,cv2.CV_32F,x,1-x,scale=.125*size*.004,borderType=cv2.BORDER_REPLICATE)
             for x in (1,0)]
    inv = 127.5/np.sqrt(1.+dx*dx+dy*dy)
    normal = np.empty((*shape,3),np.uint8)
    for i,ch in enumerate((dx,-dy,1.)):
        normal[:,:,i] = np.minimum(255.,128.+ch*inv)
    return dict(albedo=albedo, normal=normal, roughness=roughness, metallic=np.zeros(shape,np.uint8),
                height=np.rint(height*65535).astype(np.uint16))
