# Copyright (c) 2026 Lida
"""光の色を、キャラクター自身の色から選ぶ。つやの塗り（luster.py）の、天使の輪・縁の光・照り返し・影・マットキャップの色に使う。

  read(base)          人物の色を測る：髪の明るい所と影、服の影、石・瞳・花の差し色
  pick(tone, who)     光に使う色みを決める。tone は "own"（髪と服の影の色み）"accent"（石や瞳の差し色）"#rrggbb"（指定の色）
  dress(...)          材質1つの色を決める。白い髪の輪は白く光らせて縁だけを薄く染め、濃い髪の輪は髪の色を明るくする
色は OKLCh（明るさ 0〜1・鮮やかさ・色み）で考える。人が見る明るさと合うので、青でも桃でも同じ濃さに見える。

  python -m halo.shade.tones projects/lida            測った色と、選んだ色を書き出す"""
import numpy as np

M1 = np.array([[.4122214708, .5363325363, .0514459929], [.2119034982, .6806995451, .1073969566], [.0883024619, .2817188376, .6299787005]])
M2 = np.array([[.2104542553, .7936177850, -.0040720468], [1.9779984951, -2.4285922050, .4505937099], [.0259040371, .7827717662, -.8086757660]])


def linear(c): c = np.asarray(c, float); return np.where(c <= .04045, c / 12.92, ((np.maximum(c, 0) + .055) / 1.055) ** 2.4)
def encode(c): c = np.asarray(c, float); return np.where(c <= .0031308, c * 12.92, 1.055 * np.maximum(c, 1e-9) ** (1 / 2.4) - .055)
def lab(c): """線形の色 → OKLab"""; return np.cbrt(np.maximum(np.asarray(c, float) @ M1.T, 0)) @ M2.T
def unlab(q): return (np.asarray(q, float) @ np.linalg.inv(M2).T) ** 3 @ np.linalg.inv(M1).T


def color(L, C, ab):
    """明るさ・鮮やかさ・色みの向き → "#rrggbb"。画面で出せない濃さは、色みを変えずに薄める"""
    d = np.asarray(ab, float); d = d / max(np.hypot(*d), 1e-9)
    for k in np.linspace(1, 0, 41):
        c = unlab([L, C * k * d[0], C * k * d[1]])
        if c.min() > -1e-4 and c.max() < 1 + 1e-4: break
    return "#%02x%02x%02x" % tuple(int(round(float(v) * 255)) for v in np.clip(encode(c), 0, 1))


def sample(p, i, m):
    """材質1つの見えている色（線形）と、その面積 cm²。画像は間引いて読み、塗っていない黒は除く"""
    f = p.T[p.mat == i] if getattr(p, "mat", None) is not None and len(p.mats) > 1 else p.T
    if not len(f): return np.zeros((0, 3)), 0.
    area = float(np.linalg.norm(np.cross(p.V[f[:, 1]] - p.V[f[:, 0]], p.V[f[:, 2]] - p.V[f[:, 0]]), axis=1).sum() * 5e3); c = np.asarray(m.color[:3], float) * np.ones((1, 3))
    if m.texture is not None:
        a = np.asarray(m.texture); k = max(1, int((a.shape[0] * a.shape[1] / 30000) ** .5)); a = a[k // 2::k, k // 2::k]; t = a[..., :3].reshape(-1, 3) / 255.; ok = t.sum(1) > .10
        if a.shape[-1] == 4: ok &= a[..., 3].reshape(-1) > 100
        c = c * linear(t[ok] if ok.any() else t)
    elif m.vcol and p.col is not None: v = np.unique(f); c = c * p.col[v[::max(1, len(v) // 20000)]][:, :3]
    return c, area


def spread(c):
    """色の集まり → 明るい所・中ほど・影の OKLab。まぎれた数画素に引かれないよう、帯の平均を取る"""
    q = lab(c); o = q[np.argsort(q[:, 0])]; n = len(o); at = lambda a, b: o[int(n * a):max(int(n * b), int(n * a) + 1)].mean(0)
    return dict(light=at(.82, .97), mid=at(.40, .60), dark=at(.05, .22))


def read(base):
    """人物の色。{"mats": {(部品, 番号): 色}, "hair", "cast", "accent"}。cast は髪と服の影の色み、accent はいちばん鮮やかな差し色"""
    from ..vfx.skin import kind
    from .luster import CODE
    mats, group = {}, {}
    for n, p in base.parts.items():
        for i, m in enumerate(p.mats):
            k = kind(m)
            if k not in CODE or not m.visible or m.name == "影の代理" or (m.role == "flat" and k != "eye"): continue
            c, area = sample(p, i, m)
            if not len(c): continue
            mats[n, i] = q = spread(c); group.setdefault(k, []).append((area, q))
    def mean(kinds, what):
        g = [(a, q[what]) for k in kinds for a, q in group.get(k, [])]; w = sum(a for a, _ in g)
        return sum(a * q for a, q in g) / w if g else None
    hair = {w: mean(["hair"], w) for w in ("light", "mid", "dark")} if "hair" in group else None; cloth = mean(["cloth", "wing"], "dark"); cast = np.zeros(2)
    for q, w in ((hair and hair["dark"], .4), (cloth, .6)): cast = cast + (0 if q is None else w * q[1:])
    if np.hypot(*cast) < .004: cast = np.array([.004, -.012])      # 髪も服も無彩色なら、ごく薄い藤色にする（灰色の光は汚れて見える）
    A = [(np.hypot(*q["mid"][1:]) * (1.15 if k == "gem" else 1.), q["mid"]) for k in ("gem", "eye", "flower", "trim", "cloth") for a, q in group.get(k, []) if a > 1.]
    best = max(A, key=lambda x: x[0], default=None); return dict(mats=mats, hair=hair, cast=cast, accent=best[1][1:] if best and best[0] > .03 else cast)


def pick(tone, who):
    """光の色み（OKLab の a・b）と、濃さの倍率"""
    if tone == "own": return who["cast"], 1.
    if tone == "accent": return who["accent"], 1.15
    q = lab(linear([int(tone[k:k + 2], 16) / 255 for k in (1, 3, 5)])); return (q[1:], 1.15) if np.hypot(*q[1:]) > .004 else (who["cast"], .5)


def step(x, a, b): k = float(np.clip((x - a) / (b - a), 0, 1)); return k * k * (3 - 2 * k)
def blend(a, b, k): """2つの色みを、濃さによらず向きで混ぜる"""; u = lambda v: np.asarray(v, float) / max(np.hypot(*v), 1e-6); return u(a) * (1 - k) + u(b) * k


def dress(kind, q, ab, gain, tone):
    """材質1つの {項目: 色}。q は spread の結果、ab と gain は pick の結果"""
    mid, C = q["mid"], float(np.hypot(*q["mid"][1:])); k = step(mid[0], .55, .85); mix = lambda a, b: a + (b - a) * k; own = q["dark"][1:] if np.hypot(*q["dark"][1:]) > .012 else ab
    if kind == "hair":
        near = blend(mid[1:], ab, .30 if tone == "own" else .55) if C > .02 else ab; hue = ab if k > .5 else near; lit = q["light"][1:] if tone == "own" and np.hypot(*q["light"][1:]) > .003 else ab
        return dict(ring=color(mix(min(.90, mid[0] + .45), .985), mix(np.clip(C, .03, .10), .010 if tone == "own" else .022) * gain, lit if k > .5 else near), ring2=color(mix(min(.72, mid[0] + .24), .800), mix(np.clip(C * 1.2, .05, .13), .055) * gain, hue),
                    rim=color(mix(.76, .90), mix(np.clip(C * 1.1, .05, .12), .038) * gain, hue), second=color(mix(.52, .72), mix(.12, .060) * gain, hue), coat_color=color(.985, .010, hue), shade=color(mix(.66, .82), mix(.09, .045) * gain, hue))
    if kind == "metal":
        if C > .06: return dict(rim=color(.95, .05, mid[1:]), second=color(.70, .09, mid[1:]), coat_color=color(.98, .03, mid[1:]), shade=color(.68, .08, mid[1:]))
        return dict(rim=color(.95, .020 * gain, ab), second=color(.70, .055 * gain, ab), coat_color="#ffffff", shade=color(.70, .045 * gain, ab))
    if kind == "gem": return dict(rim=color(.94, .045, mid[1:]), second=color(.86, .085, mid[1:]), coat_color="#ffffff")
    if kind == "flower": h = mid[1:] if C > .012 else ab; return dict(rim=color(.955, .035, h), second=color(.86, .065, h), coat_color=color(.985, .010, h), shade=color(.79, .055, h))
    if kind == "eye": return {}
    h = blend(own, ab, .5) if tone == "own" else ab      # 服・縁飾り・羽：自分の影の色みと、全体の色みの間
    return dict(rim=color(.89, .040 * gain, h), second=color(.70, .070 * gain, h), coat_color=color(.985, .010, h), shade=color(.72, .058 * gain, h))


def main(argv=None):
    import argparse
    from .. import notes
    p = argparse.ArgumentParser(prog="python -m halo.shade.tones", description="キャラクターの色と、そこから選んだ光の色"); p.add_argument("project"); p.add_argument("--tone", nargs="+", default=["own", "accent"]); a = p.parse_args(argv)
    who = read(notes.Scene(a.project).base); show = lambda q: color(q[0], np.hypot(*q[1:]), q[1:]); H = who["hair"]
    print("髪", {k: show(v) for k, v in H.items()} if H else "なし", " 影の色み", color(.75, .06, who["cast"]), " 差し色", color(.75, .10, who["accent"]))
    for t in a.tone: print(t, dress("hair", H, *pick(t, who), t) if H else "")
    return 0


if __name__ == "__main__": raise SystemExit(main())
