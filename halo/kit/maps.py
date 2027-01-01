# Copyright (c) 2026 Lida
"""制作机の画像参照。設計に保存する時点で外部の画像を埋め込む。"""
import base64
import re
from urllib.parse import unquote, urlsplit

import numpy as np

from .exchange import TRANSFORM,UNLIT,STRENGTH,IOR


def coordinates(uv,info):
    transform = info.get("extensions",{}).get(TRANSFORM,{})
    v = uv[transform.get("texCoord",info.get("texCoord",0))]
    if not transform:
        return v
    theta = transform.get("rotation",0)
    c,s = np.cos(theta),np.sin(theta)
    return (v*transform.get("scale",[1,1]))@np.array([[c,s],[-s,c]])+transform.get("offset",[0,0])


def enable(w,key):
    for name in ("extensionsUsed","extensionsRequired"):
        pool = w.j.setdefault(name,[])
        if key not in pool:
            pool.append(key)


SLOTS = {"base":"baseColorTexture", "normal":"normalTexture", "emissive":"emissiveTexture",
         "occlusion":"occlusionTexture", "metallic_roughness":"metallicRoughnessTexture"}


def uv_name(i):
    if type(i) is not int or not 0 <= i < 8:
        raise ValueError("UV番号は0〜7です")
    return "uv" if i == 0 else f"uv{i}"


def channels(material):
    maps = material.get("maps", {})
    if not isinstance(maps,dict) or set(maps)-SLOTS.keys():
        raise ValueError("maps の画像種別を確認してください")
    if "texture" in material:
        if "base" in maps:
            raise ValueError("基本色画像の指定が重複しています")
        yield "base", dict(image=material["texture"])
    # 設計の記述順が変わってもGLBの画像番号は一定にする。
    for key in SLOTS:
        if key not in maps:
            continue
        ref = maps[key]
        if not isinstance(ref,dict) or not isinstance(ref.get("image"),str):
            raise ValueError(f"{key} に image が必要です")
        yield key, ref


def data_uri(raw, mime):
    return f"data:{mime};base64,"+base64.b64encode(raw).decode("ascii")


def embedded(g, image, source):
    from .scene import texture
    if "bufferView" in image:
        return data_uri(g.image(source), image["mimeType"])
    uri = image["uri"]
    if uri.startswith("data:image/"):
        return uri
    link = urlsplit(uri)
    name = unquote(link.path, errors="strict")
    if (link.scheme or link.netloc or link.query or link.fragment or not name
            or name.startswith("/") or "\\" in name or ":" in name or ".." in name.split("/")
            or re.search(r"[\x00-\x1f]",name)):
        raise ValueError("外部画像はGLBフォルダ内の相対パスで指定してください")
    return data_uri(*texture(name, g.folder))


def read_maps(g, src, pbr, data, notes, item):
    for channel, prop in SLOTS.items():
        owner = pbr if channel in ("base","metallic_roughness") else src
        if prop not in owner:
            continue
        info = owner[prop]
        if set(info.get("extensions",{}))-{TRANSFORM}:
            notes.add("未知の画像拡張は保持しません")
        tex = item(g.j.get("textures",[]), info["index"], "画像参照")
        image = item(g.j.get("images",[]), tex["source"], "画像")
        if tex["source"] not in g.image_cache:
            g.image_cache[tex["source"]] = embedded(g, image, tex["source"])
        ref = dict(image=g.image_cache[tex["source"]])
        if TRANSFORM in info.get("extensions",{}):
            ref["transform"] = info["extensions"][TRANSFORM]
        if "texCoord" in info:
            ref["uv"] = info["texCoord"]
        if "sampler" in tex:
            sampler = item(g.j.get("samplers",[]),tex["sampler"],"サンプラー")
            ref["sampler"] = {k:sampler[k] for k in ("wrapS","wrapT","minFilter","magFilter") if k in sampler}
        for k in ("scale","strength"):
            if k in info:
                ref[k] = info[k]
        if channel == "base" and len(ref)==1:
            data["texture"] = ref["image"]
        else:
            data.setdefault("maps",{})[channel] = ref
    if "emissiveFactor" in src:
        data["emissive"] = src["emissiveFactor"]
    for key,value in src.get("extensions",{}).items():
        if key in (UNLIT,STRENGTH,IOR):
            data.setdefault("extensions",{})[key] = value
        else:
            notes.add(f"材質拡張 {key} は保持しません")


def write_maps(w, m, folder, cache, material):
    from .scene import texture, fields, number, array
    ext = m.get("extensions",{})
    fields(ext," ".join([UNLIT,STRENGTH,IOR]),"材質拡張")
    for key,props in ext.items():
        prop = {UNLIT:"",STRENGTH:"emissiveStrength",IOR:"ior"}[key]
        fields(props,prop,key)
        if prop in props:
            x = props[prop]
            if not number(x) or x<0 or key==IOR and 0<x<1:
                raise ValueError(f"{key} の係数が不正です")
        material.setdefault("extensions",{})[key] = props
        enable(w,key)
    if "emissive" in m:
        e = array(m["emissive"], (3,), "emissive")
        if ((e < 0) | (e > 1)).any():
            raise ValueError("発光色は0〜1です")
        material["emissiveFactor"] = e.tolist()
    for key, ref in channels(m):
        extra = {"normal":"scale", "occlusion":"strength"}.get(key,"")
        fields(ref, "image uv sampler transform "+extra, key)
        source = ref["image"]
        if not isinstance(source,str):
            raise ValueError("画像の指定が不正です")
        if source not in cache:
            raw, mime = texture(source, folder)
            cache[source] = len(w.images)
            w.images.append(raw)
            w.j.setdefault("images",[]).append(dict(bufferView=w.blob(raw),mimeType=mime))
        tex = dict(source=cache[source])
        if "sampler" in ref:
            sampler = ref["sampler"]
            rules = dict(wrapS=(33071,33648,10497), wrapT=(33071,33648,10497),
                         magFilter=(9728,9729), minFilter=(9728,9729,9984,9985,9986,9987))
            fields(sampler," ".join(rules),"sampler")
            if any(type(v) is not int or v not in rules[k] for k,v in sampler.items()):
                raise ValueError("サンプラーの値が不正です")
            pool = w.j.setdefault("samplers",[])
            if sampler not in pool:
                pool.append(sampler)
            tex["sampler"] = pool.index(sampler)
        pool = w.j.setdefault("textures",[])
        if tex not in pool:
            pool.append(tex)
        info = dict(index=pool.index(tex))
        if "uv" in ref:
            uv_name(ref["uv"])
            info["texCoord"] = ref["uv"]
        if "transform" in ref:
            a = ref["transform"]
            fields(a,"texCoord rotation offset scale",TRANSFORM)
            uv_name(a.get("texCoord",0))
            for k in ("offset","scale"):
                if k in a:
                    array(a[k],(2,),k)
            if not number(a.get("rotation",0)):
                raise ValueError("UVの回転角は有限値です")
            info["extensions"] = {TRANSFORM:a}
            enable(w,TRANSFORM)
        if extra and extra in ref:
            value = ref[extra]
            if not number(value) or extra=="strength" and not 0<=value<=1:
                raise ValueError(f"{extra} の値が不正です")
            info[extra] = value
        owner = material["pbrMetallicRoughness"] if key in ("base","metallic_roughness") else material
        owner[SLOTS[key]] = info


def linear(x):
    return np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)


def srgb(x):
    x = np.clip(x,0,1)
    return np.where(x<=.0031308,12.92*x,1.055*x**(1/2.4)-.055)


def filtered(g, images, info, uv, color=False, source=None, nearest=None):
    """画素中心で補間する。色のみsRGBから線形に戻し、境界で4標本を個別に折り返す。"""
    tex = g.j["textures"][info["index"]]
    data = images[tex["source"]] if source is None else source
    sampler = g.j["samplers"][tex["sampler"]] if "sampler" in tex else {}
    h,w = data.shape[:2]
    def index(i,n,mode):
        if mode==33071:
            return i.clip(0,n-1)
        if mode==33648:
            t = i%(2*n)
            return np.minimum(t,2*n-1-t)
        return i%n
    def tap(x,y):
        a = data[index(y,h,sampler.get("wrapT")),index(x,w,sampler.get("wrapS"))]
        if source is not None:
            return a
        a = a/255.
        return linear(a) if color else a
    xy = np.asarray(uv,float)*[w,h]
    if nearest is None:
        nearest = sampler.get("magFilter",sampler.get("minFilter")) in (9728,9984,9986)
    if nearest:
        return tap(*np.floor(xy).astype(np.int64).T)
    xy -= .5
    x,y = np.floor(xy).astype(np.int64).T
    u,v = (xy-np.floor(xy)).T
    if data.ndim==3:
        u,v = u[:,None],v[:,None]
    return ((1-u)*tap(x,y)+u*tap(x+1,y))*(1-v)+((1-u)*tap(x,y+1)+u*tap(x+1,y+1))*v


def sample_map(g, images, uv_sets, info, ids, weights):
    tex = g.j["textures"][info["index"]]
    data = images[tex["source"]]
    uv = np.einsum("ni,nij->nj", weights, coordinates(uv_sets,info)[ids])
    sampler = g.j["samplers"][tex["sampler"]] if "sampler" in tex else {}
    h, w = data.shape[:2]
    for i, key in enumerate(("wrapS","wrapT")):
        mode = sampler.get(key,10497)
        x = uv[:,i]
        uv[:,i] = np.clip(x,0,1) if mode==33071 else 1-abs(x%2-1) if mode==33648 else x%1
    ix, iy = np.minimum(np.floor(uv*[w,h]).astype(int),[w-1,h-1]).T
    return data[iy,ix]
