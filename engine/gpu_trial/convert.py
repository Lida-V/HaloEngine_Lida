# Copyright (c) 2026 Lida
"""OS05 本体のHLSLを、書き換えずにVulkan用（SPIR-V）へ変換する。方式ごとに違うのは、資源の番号だけ。

    python engine/gpu_trial/convert.py    全入口の割当を数え、試作で使う入口を work/OS05/shaders へ書く

SDL_GPU の定数は1段4個・各4 KBまで。32 KBの照明の表（b5）と、草木の配置表（型付きの配列）は、読み取り用の配列へ替える。
"""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import struct
import subprocess

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "work/OS05"
DXC = WORK / "dxc_2026_11_26/bin/x64/dxc.exe"
USED = ("VSShadow0", "VSShadow1", "VSMain", "VSInk", "VSQuad", "PSSky", "PSMain", "PSInk", "PSDown", "PSFinal", "PSDepth", "PSNone")
KIND = {"vs": 0, "ps": 1, "cs": 0}


def words(b):
    return list(struct.unpack(f"<{len(b) // 4}I", b))


def reflect(b):
    """使われている資源の一覧。[種類, 名前, 変数, 大きさか次元, 配列, マルチサンプル]"""
    w, i = words(b), 5
    name, deco, member, kind, const, var = {}, {}, {}, {}, {}, []
    while i < len(w):
        n, op = w[i] >> 16, w[i] & 0xffff
        a = w[i + 1:i + n]
        if op == 5: name[a[0]] = struct.pack(f"<{len(a) - 1}I", *a[1:]).split(b"\0")[0].decode()
        elif op == 71: deco.setdefault(a[0], {})[a[1]] = a[2:]
        elif op == 72: member.setdefault(a[0], {}).setdefault(a[1], {})[a[2]] = a[3:]
        elif 19 <= op <= 33: kind[a[0]] = (op, a[1:])
        elif op == 43: const[a[1]] = a[2]
        elif op == 59: var.append(a)
        i += n

    def size(t):
        op, a = kind[t]
        if op in (21, 22): return a[0] // 8
        if op == 23: return size(a[0]) * a[1]
        if op == 24: return 16 * a[1]
        if op == 28: return const[a[1]] * deco[t][6][0]
        k, m = len(a) - 1, member[t]
        return m[k][35][0] + (m[k][7][0] * kind[a[k]][1][1] if kind[a[k]][0] == 24 else size(a[k]))

    out = []
    for t, v, c, *_ in var:
        if 33 not in deco.get(v, {}):
            continue
        q = kind[t][1][1]
        op, a = kind[q]
        if op == 26: r = ["P", 0, 0, 0]
        elif op == 25: r = ["B" if a[1] == 5 else "T", 3 if a[1] == 3 else 2, a[3], a[4]]
        elif c == 12 or 3 in deco.get(q, {}): r = ["S", 0, 0, 0]
        else: r = ["U", (size(q) + 15) // 16 * 16, 0, 0]
        out.append([r[0], name[v].removeprefix("type."), v, *r[1:]])
    return out


def renumber(b, where, typed=True):
    """変数 → (組, 番号) に書き換える。型付きの配列を使わない入口からは、その宣言も外す（wgpu は宣言だけで拒む）"""
    w, i = words(b), 5
    while not typed and i < len(w) and w[i] & 0xffff == 17:
        if w[i + 1] in (46, 47): del w[i:i + 2]
        else: i += 2
    i = 5
    while i < len(w):
        n, op = w[i] >> 16, w[i] & 0xffff
        if op == 71 and w[i + 1] in where and w[i + 2] in (33, 34):
            w[i + 3] = where[w[i + 1]][w[i + 2] == 33]
        i += n
    return struct.pack(f"<{len(w)}I", *w)


def source(api):
    s = (ROOT / "engine/shaders.hlsl").read_text("utf8")
    if api == "sdl":
        a = "cbuffer Lighting : register(b5) { float4 lt[2048]; }"
        assert s.count(a) == 1
        s = s.replace(a, "StructuredBuffer<float4> lt : register(t40);")
        s, n = re.subn(r"(?m)^Buffer<", "StructuredBuffer<", s)      # 草木の配置表
        assert n == 2
    if api == "wgpu":      # 奥行きの絵は、比較用と読み取り用で口を分ける。補間は4点を読んで行う
        raw = """Texture2D<float> shadowRaw0 : register(t41); Texture2D<float> shadowRaw1 : register(t42); Texture2DArray<float> shadowRawLamp : register(t43);
float rawShadow(Texture2D<float> t, float2 u) {
  float2 p = u * 4096 - .5, f = frac(p); int2 i = int2(floor(p));
  float a = t.Load(int3(clamp(i, 0, 4095), 0)), b = t.Load(int3(clamp(i + int2(1, 0), 0, 4095), 0)), c = t.Load(int3(clamp(i + int2(0, 1), 0, 4095), 0)), d = t.Load(int3(clamp(i + 1, 0, 4095), 0));
  return lerp(lerp(a, b, f.x), lerp(c, d, f.x), f.y); }
"""
        k = "cbuffer OneLight : register(b2)"
        assert s.count(k) == 1
        s, n = re.subn(r"shadow([01])\.SampleLevel\(clampS, (u \+ float2\(cos\(t\), sin\(t\)\) \* r|v), 0\)", r"rawShadow(shadowRaw\1, \2)", s.replace(k, raw + k))
        assert n == 3 and s.count("lampSh.Load(") == 1
        s = s.replace("lampSh.Load(", "shadowRawLamp.Load(")
    # 関数の戻り値に付けた precise は dxc では効かず、乱数が変わって葉や雲の模様がずれる
    a = "precise float h31(float3 p) { p = frac(p * .1031); p += dot(p, p.zyx + 31.32); return frac((p.x + p.y) * p.z); }"
    assert s.count(a) == 1
    s = s.replace(a, "float h31(float3 v) { precise float3 p = frac(v * .1031); precise float d = dot(p, p.zyx + 31.32); p += d; precise float r = (p.x + p.y) * p.z; return frac(r); }")
    return s + "\nvoid PSNone() {}\n"      # 影だけの段。SDL_GPU は画素の段を省けない


def entries(s):
    return re.findall(r"^\w+ ((?:VS|PS)\w+)\(", s, re.M)


def compiled(file, entry, stage):
    out = WORK / "shaders" / f"{file.stem}_{entry}.tmp"
    r = subprocess.run([str(DXC), "-T", stage + "_6_0", "-E", entry, "-spirv", "-HV", "2018", "-fspv-target-env=vulkan1.1", "-Fo", str(out), str(file)],
                       capture_output=True, text=True, encoding="utf8", errors="replace")
    if r.returncode:
        raise RuntimeError(f"{entry}: {r.stderr[:600]}")
    b = out.read_bytes()
    out.unlink()
    return b


def number(api, stage, res):
    """方式ごとの決まりに沿った番号"""
    pick = lambda k: [r for r in res if r[0] in k]
    where = {}
    if api != "sdl":
        for n, r in enumerate(res):
            where[r[2]] = (KIND[stage], n)
        return where
    first = {"vs": 0, "ps": 2, "cs": 0}[stage]
    tex, buf = pick("T"), pick("S")
    write = [r for r in buf if r[1] == "moved"]
    for n, r in enumerate(tex + [r for r in buf if r not in write]):
        where[r[2]] = (first, n)
    for n, r in enumerate(pick("P")):      # 標本化の設定は、画像と同じ番号に重ねる
        assert n < len(tex)
        where[r[2]] = (first, n)
    for n, r in enumerate(write):
        where[r[2]] = (1, n)
    for n, r in enumerate(pick("U")):
        where[r[2]] = (first + 1 + (stage == "cs"), n)
    return where


def build(api, names=USED):
    out = WORK / "shaders" / api
    out.mkdir(parents=True, exist_ok=True)
    f = WORK / "shaders" / f"{api}.hlsl"
    f.write_text(source(api), "utf8", newline="\n")
    jobs = [(f, e, e[:2].lower()) for e in names] + [(ROOT / "engine/gpu_trial/skin.hlsl", "CSSkin", "cs")]

    def one(j):
        b = compiled(*j)
        res = reflect(b)
        if all(r[0] != "B" for r in res) or api != "sdl":
            n = number(api, j[2], res)
            (out / (j[1] + ".spv")).write_bytes(renumber(b, n, any(r[0] == 'B' for r in res)))
            (out / (j[1] + ".txt")).write_text("".join(f"{r[0]} {r[1]} {n[r[2]][0]} {n[r[2]][1]} {r[3]} {r[4]} {r[5]}\n" for r in res), "utf8", newline="\n")
        return j[1], res
    with ThreadPoolExecutor(8) as p:
        return dict(p.map(one, jobs))


def survey():
    """本体の全入口が、SDL_GPU の上限に収まるか"""
    rows = build("base", entries(source("base")))
    rows.pop("CSSkin")
    table = {}
    for e, r in rows.items():
        c = lambda k: sum(x[0] == k for x in r)
        why = []
        if c("U") > 4: why.append(f"定数{c('U')}個")
        if max([x[3] for x in r if x[0] == "U"], default=0) > 4096: why.append("4 KBを超える定数")
        if c("T") > 16: why.append(f"画像{c('T')}枚")
        if c("B"): why.append("型付きの配列")
        table[e] = dict(constants=c("U"), textures=c("T"), buffers=c("S") + c("B"), sdl=why)
    return table


if __name__ == "__main__":
    t = survey()
    (WORK / "survey.json").write_text(json.dumps(t, ensure_ascii=False, indent=1), "utf8")
    bad = {k: v["sdl"] for k, v in t.items() if v["sdl"]}
    print("入口", len(t), "変換できた", len(t), "SDL_GPUにそのまま載らない", len(bad))
    for k, v in bad.items():
        print(" ", k, "・".join(v))
    fit = build("sdl", entries(source("sdl")))
    fit.pop("CSSkin")
    n = lambda r, k: sum(x[0] == k for x in r)
    left = [e for e, r in fit.items() if n(r, "B") or n(r, "U") > 4 or n(r, "T") > 16 or n(r, "S") > 8 or max([x[3] for x in r if x[0] == "U"], default=0) > 4096]
    print("定数の表と草木の配置表を配列へ替えた後に載らない入口", left, "PSMain", {k: n(fit["PSMain"], k) for k in "UTS"})
    build("wgpu", entries(source("wgpu")))
