# Copyright (c) 2026 Lida
"""OS06 SDL_GPU の描画ライブラリと、シェーダーの束を作る。Windows で全体を、macOS でシェーダーを作れる（取得はしない）。

    python engine/build_gpu.py             両方
    python engine/build_gpu.py shaders     engine の hlsl を直した後。約5秒
    python3 engine/build_gpu.py shaders    macOS は Vulkan SDK の VULKAN_SDK/bin/dxc または PATH の dxc を使う
    python engine/build_gpu.py ao          XeGTAO を使うとき。work/lighting の中だけに置く
    python engine/build_gpu.py library     engine/halo_gpu.cpp を直した後。Linux x64・macOS arm64（仮）用と、照合用の Windows x64 用

Windows で使う物は work/OS05 の dxc（公式の v1.10.2611）、work/EI15 のZig、work/OS04 のSDL3の見出し、bin/sdl。
シェーダーは本体の hlsl を書き換えず、写しの上で次の点だけ替える。
  大きい定数（照明の表・動く影）と型付きの配列 → 読み取り用の配列（SDL_GPU の定数は4個・各4 KBまで）
  乱数の式の precise → 途中の変数へ付ける（dxc は関数の戻り値の印を使わない）
  画素の傾き（ddx・ddy・fwidth）→ 4画素で1つの値と決める
  XeGTAO の整数の画像 → 小数の画像（SDL_GPU は整数の画像を標本化に使えない）
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from halo.core import gpu

DXC = ROOT / "work/OS05/dxc_2026_11_26/bin/x64/dxc.exe"
ZIG = ROOT / "work/EI15/tools/ziglang/zig.exe"
SDL = ROOT / "work/OS04/source/SDL3-3.4.22/include"
ENTRY = {
    "shaders": "VSShadow0 VSShadow1 VSShadowL VSShadowMask VSMain VSInk VSQuad PSNone PSShadowMask PSMain PSPlain PSLeaf PSPlainToon PSInk PSSky PSDown PSBright PSFinal PSSoftX PSSoftY PSGiX PSGiY VSTuft PSTuft VSGrove VSGroveInk VSGrove0 VSGrove1 VSGroveL VSFlow VSCrest VSSheet VSDrop PSDrop PSIceDepth PSBake PSOverlay".split(),
    "lighting_post": "PSDepthLT PSNearLT PSReflectLT PSComposeLT PSLensLT PSBlurXLT PSBlurYLT PSIndirect PSOptics PSLinear".split(),
    "moving_bounce": ["PSMovingBounce", "PSRelay"], "wave_surface": ["PSFlow", "PSCrest"],
    "temporal": "VSMeshMotion VSTreeMotion VSGrassMotion BackgroundMotion ObjectMotion FilterHistory HistoryColor".split(), "fsr1": "ScaleLinear Easu Rcas".split(),
    "vfx": "VfxVS VfxPS VfxGas VfxSoft VfxBend VfxHaze VfxSkin VfxSkinSoft VfxModelVS VfxModelPS VfxCastVS VfxCastPS VfxShade VfxVeil VfxGlassPS VfxGlassBack".split()}
LIMIT = dict(U=4, T=16, S=8)


def words(b):
    return list(struct.unpack(f"<{len(b) // 4}I", b))


def reflect(b):
    """使われている資源。[種類, 元の番号, 変数, 定数の大きさか画像の次元, 配列, マルチサンプル]"""
    w, i = words(b), 5
    deco, member, kind, const, var = {}, {}, {}, {}, []
    while i < len(w):
        n, op = w[i] >> 16, w[i] & 0xffff
        a = w[i + 1:i + n]
        if op == 71: deco.setdefault(a[0], {})[a[1]] = a[2:]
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
        elif op == 25:
            if a[1] == 5 or kind[a[0]][0] != 22: raise SystemExit(f"型付きの配列か整数の画像が残っています（t{deco[v][33][0]}）")
            r = ["T", {2: 4, 3: 3}.get(a[1], 2), a[3], a[4]]      # 2 平面 3 立方体 4 立体
        elif c == 12 or 3 in deco.get(q, {}): r = ["S", 0, 0, 0]
        else: r = ["U", (size(q) + 15) // 16 * 16, 0, 0]
        out.append([r[0], deco[v][33][0], v, *r[1:]])
    return out


def number(stage, res):
    """SDL_GPU の決まり。頂点は組0・1、画素は組2・3。画像 → 配列の順に並べ、標本化は画像と同じ番号へ重ねる"""
    first, where = (0 if stage == "vs" else 2), {}
    pick = lambda k: [r for r in res if r[0] == k]
    for n in range(len(pick("P")) - len(pick("T"))): res.append(["T", 47, -1 - n, 2, 0, 0])      # 組の数をそろえる空の画像
    for k, n in LIMIT.items():
        if len(pick(k)) > n: raise SystemExit(f"{k} が {len(pick(k))} 個で、上限 {n} を超えています")
    if any(r[3] > 4096 for r in pick("U")): raise SystemExit("4 KBを超える定数があります")
    for n, r in enumerate(pick("T") + pick("S")): where[r[2]] = (first, n)
    for n, r in enumerate(pick("P")): where[r[2]] = (first, n)
    for n, r in enumerate(pick("U")): where[r[2]] = (first + 1, n)
    return where


def renumber(b, where):
    w, i = words(b), 5
    while i < len(w):
        n, op = w[i] >> 16, w[i] & 0xffff
        if op == 71 and w[i + 1] in where and w[i + 2] in (33, 34): w[i + 3] = where[w[i + 1]][w[i + 2] == 33]
        i += n
    return struct.pack(f"<{len(w)}I", *w)


def swap(s, a, b, times=1):
    if s.count(a) != times: raise SystemExit(f"元のシェーダーの書き方が変わっています：{a[:70]}")
    return s.replace(a, b)


def coarse(s):
    """fxc の ddx・ddy・fwidth は4画素で1つの値。dxc は決めないので、合わせる（石のひびや樹皮の凹凸が変わる）"""
    return "#define fwidth(x) (abs(ddx_coarse(x)) + abs(ddy_coarse(x)))\n" + re.sub(r"\bdd([xy])\(", r"dd\1_coarse(", s)


def source():
    read = lambda n: (ROOT / f"engine/{n}{'' if n.endswith('.h') else '.hlsl'}").read_bytes().decode("utf-8-sig").replace("\r\n", "\n")
    s = read("shaders")
    s = swap(s, "cbuffer Lighting : register(b5) { float4 lt[2048]; }", "StructuredBuffer<float4> lt : register(t40);")
    s = re.sub(r"(?m)^Buffer<", "StructuredBuffer<", s)
    s = coarse(s)
    s = swap(s, "precise float h31(float3 p) { p = frac(p * .1031); p += dot(p, p.zyx + 31.32); return frac((p.x + p.y) * p.z); }",
             "float h31(float3 v) { precise float3 p = frac(v * .1031); precise float d = dot(p, p.zyx + 31.32); p += d; precise float r = (p.x + p.y) * p.z; return frac(r); }")
    post = swap(read("lighting_post"), "Texture2D<uint> ltVisibility", "Texture2D<float> ltVisibility")
    move = read("moving_bounce")
    i = move.index("cbuffer DynamicShade : register(b7) {")
    j = move.index("}", i) + 1
    if re.sub(r"//.*|\s", "", move[i:j]) != "cbufferDynamicShade:register(b7){float4shadeCount;float4shadePart[288];uint4shadeMask[192];}":
        raise SystemExit("DynamicShade の並びが変わっています")
    rest = re.sub(r"\bshadeMask\[(2\*j\+\(k>>7\))\]", r"asuint(dynamicShade[289+\1])", move[j:])
    rest = re.sub(r"\bshadePart\[", "dynamicShade[1+", re.sub(r"\bshadeCount\b", "dynamicShade[0]", rest))
    if "shadeMask" in rest: raise SystemExit("shadeMask の使い方が変わっています")
    move = move[:i] + "StructuredBuffer<float4> dynamicShade : register(t41);" + rest
    past = swap(read("temporal"), '#include "shaders.hlsl"\n', "")
    past = coarse(swap(swap(past, "    float4 oldBones[768];\n}", "}\nStructuredBuffer<float4> oldBones : register(t42);"), "#define HALO_HISTORY\n", ""))
    past = re.sub(r"\b(Mesh|Tree|Grass)Motion\(", r"VS\1Motion(", past)
    fsr = "".join(read(f"fsr1/{n}") for n in ("ffx_a.h", "ffx_fsr1.h", "upscale")).replace('#include "ffx_a.h"\n', "").replace('#include "ffx_fsr1.h"\n', "")
    i = fsr.index("#define A_GPU 1")      # 設定は、読み込む本文より先に置く
    fsr = "#define A_GPU 1\n#define A_HLSL 1\n#define FSR_EASU_F 1\n#define FSR_RCAS_F 1\n" + fsr[:i] + re.sub(r"(?m)^#define (A_GPU|A_HLSL|FSR_EASU_F|FSR_RCAS_F) 1\n", "", fsr[i:])
    return {"temporal": "#define HALO_HISTORY\n" + s + "\n" + past, "fsr1": fsr, "shaders": s + "\nvoid PSNone() {}\nfloat4 PSOverlay(Q q) : SV_Target { return src.Load(int3(q.h.xy, 0)); }\n", "lighting_post": s + "\n" + post, "moving_bounce": s + "\n" + move, "wave_surface": s + "\n" + read("wave_surface"), "vfx": coarse(read("vfx"))}


def shader_compiler():
    """コンパイルは一時フォルダで実行するので、相対指定もここで絶対パスにする。"""
    if sys.platform != "darwin":
        if not DXC.is_file(): raise SystemExit("work/OS05 に dxc がありません")
        return DXC, "dxc v1.10.2611"
    sdk = os.environ.get("VULKAN_SDK")
    binary = Path(sdk) / "bin/dxc" if sdk else shutil.which("dxc")
    if not binary or not Path(binary).is_file() or not os.access(binary, os.X_OK):
        raise SystemExit("dxc を実行できません。VULKAN_SDK を SDK の macOS フォルダに設定するか、"
                         "指定を解除して PATH に dxc のあるフォルダを追加してください。")
    binary = Path(binary).resolve()
    try:
        version = subprocess.run([str(binary), "--version"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise SystemExit(f"dxc を起動できません。{exc}") from None
    if version.returncode:
        raise SystemExit(f"dxc の版を確認できません。{version.stderr[:500]}")
    match = re.search(r"\b[0-9]+(?:\.[0-9]+){3}\b", version.stdout)
    return binary, f"dxc {match[0]}" if match else "dxc (macOS)"


def shaders():
    dxc, compiler = shader_compiler()
    before = gpu.digest(gpu.SHADERS)
    with tempfile.TemporaryDirectory(prefix="halo_gpu_") as t:
        t = Path(t)
        for k, v in source().items(): (t / f"{k}.hlsl").write_text(v, "utf8", newline="\n")

        def one(job):
            f, e = job
            stage, out = "vs" if e.startswith("VS") or e.endswith("VS") else "ps", t / f"{e}.spv"
            r = subprocess.run([str(dxc), "-T", stage + "_6_0", "-E", e, "-spirv", "-HV", "2018", "-fspv-target-env=vulkan1.1", "-Fo", str(out), f"{f}.hlsl"],
                               cwd=t, capture_output=True, text=True, encoding="utf8", errors="replace")
            if r.returncode: raise SystemExit(f"{e}: {r.stderr[:1500]}")
            b = out.read_bytes()
            res = reflect(b)
            where = number(stage, res)
            slots = b"".join(struct.pack("<7I", ord(x[0]), x[1], *where[x[2]], x[3], x[4], x[5]) for x in res)
            return e.encode().ljust(32, b"\0") + struct.pack("<2I", len(b), len(res)) + slots + renumber(b, where)
        jobs = [(f, e) for f, es in ENTRY.items() for e in es]
        with ThreadPoolExecutor(8) as p: parts = list(p.map(one, jobs))
    data = struct.pack("<2I", 0x31475348, len(parts)) + b"".join(parts)
    if gpu.digest(gpu.SHADERS) != before: raise SystemExit("作っている間にシェーダーが変わりました。もう一度実行してください")
    return save(gpu.PLACE / "shaders.bin", data, dict(source_sha256=before, entries=len(parts), compiler=compiler + " -HV 2018"))


def ao():
    """XeGTAO（MIT、work/lighting に取得済みの物）を、制作機の中だけで使う形へ変える。bin には入れない"""
    here = ROOT / "work/lighting/XeGTAO"
    if not (here / "XeGTAO.hlsli").is_file(): raise SystemExit("XeGTAO がありません。python engine/setup_lighting.py")
    with tempfile.TemporaryDirectory(prefix="halo_gpu_") as t:
        t = Path(t)
        for n in ("MainPass.hlsli", "XeGTAO.h"):
            (t / n).write_text((here / n).read_text("utf8").replace("RWTexture2D<uint>", "RWTexture2D<float>").replace("RWTexture2D<unorm float>", "RWTexture2D<float>"), "utf8")
        s = (ROOT / "engine/lighting_ao.hlsl").read_text("utf8")
        s = swap(s, "RWTexture2D<uint> outputTerm", '[[vk::image_format("r32f")]] RWTexture2D<float> outputTerm')
        s = swap(s, "RWTexture2D<unorm float> edges", '[[vk::image_format("r32f")]] RWTexture2D<float> edges')
        (t / "ao.hlsl").write_text(s, "utf8")
        r = subprocess.run([str(DXC), "-T", "cs_6_0", "-E", "CSAO", "-spirv", "-HV", "2018", "-fspv-target-env=vulkan1.1", "-Fo", "ao.spv", "ao.hlsl"], cwd=t, capture_output=True, text=True, encoding="utf8", errors="replace")
        if r.returncode: raise SystemExit(r.stderr[:1500])
        b = (t / "ao.spv").read_bytes()
    where = {}
    for v, at in binding(b).items(): where[v] = {"t0": (0, 0), "s0": (0, 0), "u0": (1, 0), "u1": (1, 1), "b0": (2, 0)}[at]
    (here / "ao.spv").write_bytes(renumber(b, where))
    return dict(file="work/lighting/XeGTAO/ao.spv", bytes=len(b))


def binding(b):
    """{変数: 元の番号}。計算シェーダー用"""
    w, i, deco, kind, out = words(b), 5, {}, {}, {}
    while i < len(w):
        n, op = w[i] >> 16, w[i] & 0xffff
        a = w[i + 1:i + n]
        if op == 71 and a[1] == 33: deco[a[0]] = a[2]
        elif 19 <= op <= 33: kind[a[0]] = (op, a[1:])
        elif op == 59 and a[1] in deco:
            q = kind[kind[a[0]][1][1]]
            out[a[1]] = {25: "u" if q[1][5:6] == [2] else "t", 26: "s"}.get(q[0], "b") + str(deco[a[1]])
        i += n
    return out


def save(path, data, info):
    path.parent.mkdir(parents=True, exist_ok=True)
    fresh = path.with_name(path.name + ".next")
    fresh.write_bytes(data)
    os.replace(fresh, path)
    info = dict(version=gpu.VERSION, **info, sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))
    path.with_suffix(path.suffix + ".json").write_text(json.dumps(info, ensure_ascii=False, indent=1) + "\n", "utf8", newline="\n")
    return dict(file=os.path.relpath(path, ROOT) if path.is_relative_to(ROOT) else str(path), bytes=len(data))


def library(target):
    win = target.startswith("win")
    mac = target.startswith("darwin")       # Mac は SDL3 をつながずに作り、開くときに見つける（brew の置き場所が端末で違う）
    lib = None if mac else ROOT / "bin/sdl" / target / ("SDL3.dll" if win else "libSDL3.so.0")
    cpu = "x86_64-windows-gnu" if win else "aarch64-macos.11.0" if mac else "x86_64-linux-gnu.2.28"
    before = gpu.digest(gpu.SOURCES)
    env = dict(os.environ, ZIG_GLOBAL_CACHE_DIR=str(ROOT / "work/EI15/cache"))
    with tempfile.TemporaryDirectory(prefix="halo_gpu_", ignore_cleanup_errors=True) as t:      # リンカへ日本語のパスを渡さない
        if lib: shutil.copy2(lib, Path(t) / lib.name)
        out = Path(t) / gpu.FILES[target]
        r = subprocess.run([str(ZIG), "c++", "-target", cpu, "-std=c++17", "-O2", "-shared", "-DHALO_GPU", "-fvisibility=hidden", "-ffp-contract=off", *([] if win else ["-fPIC"]),
                            f"-I{SDL}", f"-I{ROOT / 'engine'}", str(ROOT / "engine/halo_gpu.cpp"), *([str(Path(t) / lib.name)] if lib else ["-Wl,-undefined,dynamic_lookup", f"-Wl,-install_name,@rpath/{out.name}"]), "-g0", "-s", "-o", str(out)], env=env, cwd=t, capture_output=True, text=True, encoding="utf8", errors="replace")
        if r.returncode: raise SystemExit(f"{target}\n{r.stderr[:4000]}")
        data = out.read_bytes()
    if gpu.digest(gpu.SOURCES) != before: raise SystemExit("作っている間にソースが変わりました。もう一度実行してください")
    return save(gpu.PLACE / target / gpu.FILES[target], data, dict(target=target, source_sha256=before, compiler="zig 0.14.1 c++"))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    want = sys.argv[1:] or ["shaders", "library"]
    if set(want) - {"shaders", "library", "ao"}: raise SystemExit(__doc__)
    if sys.platform == "darwin":
        if want != ["shaders"]:
            raise SystemExit("macOS で作れるのはシェーダーだけです。python3 engine/build_gpu.py shaders を実行してください")
    elif sys.platform != "win32":
        raise SystemExit("Windows の制作機で作り、bin/gpu を配ります")
    jobs = ([ao] if "ao" in want else []) + ([shaders] if "shaders" in want else []) + ([lambda k=k: library(k) for k in gpu.FILES] if "library" in want else [])
    with ThreadPoolExecutor(4) as p: r = [j.result() for j in [p.submit(j) for j in jobs]]
    print(json.dumps(r, ensure_ascii=False, indent=1))
