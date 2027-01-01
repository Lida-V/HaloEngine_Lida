"""NS15　編集用の正投影。NumPyだけでまとめて塗り、画素ごとの面番号も返す（クリックで面を選ぶ）。

DLL・シェーダーを使わないので、Windows・macOS・Linux で同じ絵になる。
"""
from dataclasses import dataclass, field
import numpy as np
from PIL import Image

BACK = np.array([24, 31, 43], np.float32)
VIEWS = {"前": (0., 0.), "後": (180., 0.), "左": (90., 0.), "右": (-90., 0.), "上": (-90., 90.),
         "斜め": (-52., 28.)}


@dataclass
class View:
    """yaw 0度で +X 側から見る（エンジンの正面と同じ）。scale は 画素/m。"""
    size: tuple = (820, 640)
    yaw: float = -52.
    pitch: float = 28.
    scale: float = 5000.
    centre: np.ndarray = field(default_factory=lambda: np.zeros(3))

    @property
    def basis(self):
        """列は 画面の右・上・手前。"""
        a, b = np.radians([self.yaw, self.pitch])
        right = np.array([-np.sin(a), np.cos(a), 0.])
        front = np.array([np.cos(a)*np.cos(b), np.sin(a)*np.cos(b), np.sin(b)])
        return np.stack([right, np.cross(front, right), front], 1)

    def project(self, p):
        """世界 m → 画面の x（右）・y（下）・手前の深さ m。"""
        q = (np.asarray(p, float)-self.centre) @ self.basis
        w, h = self.size
        return np.stack([q[..., 0]*self.scale+(w-1)/2, (h-1)/2-q[..., 1]*self.scale, q[..., 2]], -1)

    def flat(self, p):
        return self.project(p)[..., :2]

    def move(self, pixels):
        """画面の移動量（x右・y下）→ 世界の移動量。画面に平行。"""
        dx, dy = np.asarray(pixels, float)/self.scale
        return self.basis[:, 0]*dx-self.basis[:, 1]*dy

    def slide(self, start, pixels, plane=None, axis=None):
        """start を画面上で pixels 動かした世界の位置。plane・axis があれば、その中だけで動かす。"""
        start = np.asarray(start, float)
        free = np.eye(3)
        if plane:
            free = free[["xyz".index(k) for k in plane]]
        if axis:
            row = np.eye(3)["xyz".index(axis)]
            if not (free @ row).any():
                return start.copy()
            free = row[None]
        elif not plane:
            return start+self.move(pixels)
        flat = np.stack([free @ self.basis[:, 0], -(free @ self.basis[:, 1])])*self.scale
        # 真横から見た断面は、画面で動かせる向きだけを使う。
        amount = np.linalg.lstsq(flat, np.asarray(pixels, float), rcond=.05)[0]
        return start+amount @ free

    def fit(self, lo, hi):
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        self.centre = (lo+hi)/2
        self.scale = .84*min(self.size)/max(float(np.linalg.norm(hi-lo)), 1e-6)


def scan(points, triangles, size):
    """三角 → 画素。横の区間へまとめて展開し、手前の三角の番号を返す（無い所は -1）。"""
    w, h = size
    winner = np.full(w*h, -1, np.int64)
    q = points[triangles]
    y0 = np.maximum(np.ceil(q[:, :, 1].min(1)-1e-9), 0).astype(np.int64)
    y1 = np.minimum(np.floor(q[:, :, 1].max(1)+1e-9), h-1).astype(np.int64)
    e1, e2 = q[:, 1]-q[:, 0], q[:, 2]-q[:, 0]
    det = e1[:, 0]*e2[:, 1]-e1[:, 1]*e2[:, 0]
    good = (y1 >= y0) & (np.abs(det) > 1e-9) & (q[:, :, 0].max(1) >= 0) & (q[:, :, 0].min(1) <= w-1)
    ids = np.flatnonzero(good)
    if not len(ids):
        return winner.reshape(h, w)
    zx = np.zeros(len(q))
    zy = zx.copy()
    zx[ids] = (e1[ids, 2]*e2[ids, 1]-e2[ids, 2]*e1[ids, 1])/det[ids]
    zy[ids] = (e1[ids, 0]*e2[ids, 2]-e2[ids, 0]*e1[ids, 2])/det[ids]

    def expand(first, last):
        n = last-first+1
        at = np.repeat(np.arange(len(n)), n)
        return at, np.arange(n.sum())-np.repeat(np.cumsum(n)-n, n)+first[at]

    at, y = expand(y0[ids], y1[ids])
    tri = ids[at]
    left, right = np.full(len(y), np.inf), np.full(len(y), -np.inf)
    for a, b in ((0, 1), (1, 2), (2, 0)):
        pa, pb = q[tri, a], q[tri, b]
        rise = pb[:, 1]-pa[:, 1]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (y-pa[:, 1])/rise
            x = pa[:, 0]+t*(pb[:, 0]-pa[:, 0])
        hit = (np.abs(rise) > 1e-12) & (t >= -1e-9) & (t <= 1+1e-9)
        left[hit], right[hit] = np.minimum(left[hit], x[hit]), np.maximum(right[hit], x[hit])
        level = (np.abs(rise) <= 1e-12) & (np.abs(y-pa[:, 1]) < 1e-9)
        for p in (pa, pb):
            left[level], right[level] = np.minimum(left[level], p[level, 0]), np.maximum(right[level], p[level, 0])
    some = np.isfinite(left) & np.isfinite(right)
    y, tri, left, right = y[some], tri[some], left[some], right[some]
    x0 = np.maximum(np.ceil(left-1e-9), 0).astype(np.int64)
    x1 = np.minimum(np.floor(right+1e-9), w-1).astype(np.int64)
    some = x1 >= x0
    y, tri, x0, x1 = y[some], tri[some], x0[some], x1[some]
    at, x = expand(x0, x1)
    y, tri = y[at], tri[at]
    z = q[tri, 0, 2]+zx[tri]*(x-q[tri, 0, 0])+zy[tri]*(y-q[tri, 0, 1])
    pixel = y*w+x
    depth = np.full(w*h, -np.inf)
    np.maximum.at(depth, pixel, z)
    front = z == depth[pixel]
    winner[pixel[front]] = tri[front]
    return winner.reshape(h, w)


@dataclass
class Mesh:
    """出力部品をまとめた描画用の配列。labels は面番号 → 面の名前（mount/face3、holeA/wall）。"""
    V: np.ndarray
    N: np.ndarray
    T: np.ndarray
    color: np.ndarray
    face: np.ndarray
    labels: list

    @classmethod
    def of(cls, parts, linear):
        V, N, T, color, face, labels, base = [], [], [], [], [], [], 0
        for name, p in parts.items():
            V.append(p["V"])
            N.append(p["N"])
            T.append(p["T"]+base)
            base += len(p["V"])
            color.append(np.array([linear(c)[:3] for c in p["info"]["colors"]])[p["mat"]])
            face.append(p["face_ids"]+len(labels))
            labels += [(name, label) for label in p["info"]["faces_by_index"]]
        if not V:
            return cls(np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3), int), np.zeros((0, 3)),
                       np.zeros(0, int), [])
        return cls(*(np.concatenate(x) for x in (V, N, T, color, face)), labels)


def draw(mesh, view, selected=(), clay=False, smooth=1, under=None):
    """色の画像と、画素ごとの面番号（無い所は -1）。selected の面を明るくする。"""
    if smooth < 1:                                  # つかんで動かす間は縦横半分で塗る
        w, h = view.size
        low = View((w//2, h//2), view.yaw, view.pitch, view.scale/2, view.centre)
        image, faces = draw(mesh, low, selected, clay, 1, under)
        return image.repeat(2, 0).repeat(2, 1), faces.repeat(2, 0).repeat(2, 1)
    if smooth > 1:
        big = View(tuple(k*smooth for k in view.size), view.yaw, view.pitch, view.scale*smooth, view.centre)
        image, faces = draw(mesh, big, selected, clay, 1, under)
        small = np.asarray(Image.fromarray(image).reduce(smooth))
        return small, faces[smooth//2::smooth, smooth//2::smooth]
    w, h = view.size
    rgb = np.empty((h, w, 3), np.float32)
    if under is None:
        rgb[:] = BACK
    else:
        rgb[:] = np.asarray(under if under.size == (w, h) else under.resize((w, h)), np.float32)
    points = view.project(mesh.V) if len(mesh.V) else np.zeros((0, 3))
    winner = scan(points, mesh.T, (w, h)) if len(mesh.T) else np.full((h, w), -1, np.int64)
    on = winner >= 0
    faces = np.full((h, w), -1, np.int64)
    if on.any():
        ids = winner[on]
        yy, xx = np.nonzero(on)
        a, b, c = points[mesh.T[ids]].transpose(1, 0, 2)
        dx, dy = xx-a[:, 0], yy-a[:, 1]
        det = (b[:, 0]-a[:, 0])*(c[:, 1]-a[:, 1])-(b[:, 1]-a[:, 1])*(c[:, 0]-a[:, 0])
        u = (dx*(c[:, 1]-a[:, 1])-dy*(c[:, 0]-a[:, 0]))/det
        v = ((b[:, 0]-a[:, 0])*dy-(b[:, 1]-a[:, 1])*dx)/det
        n = np.einsum("ki,kij->kj", np.stack([1-u-v, u, v], 1), mesh.N[mesh.T[ids]]) @ view.basis
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        n[n[:, 2] < 0] *= -1                                   # 厚みのない面は裏からも見せる
        light = .22+.62*np.clip(n @ np.array([-.44, .62, .65]), 0, 1)+.16*n[:, 2]
        light += .10*np.clip(n @ np.array([.85, -.2, .48]), 0, 1)
        paint = np.broadcast_to([.60, .64, .70], (len(ids), 3)) if clay else mesh.color[ids]
        faces[on] = mesh.face[ids]
        chosen = np.isin(faces[on], list(selected))
        paint = np.where(chosen[:, None], paint*.55+np.array([.05, .42, .36]), paint)
        gloss = .22*np.clip(n @ np.array([-.24, .34, .909]), 0, 1)**38
        rgb[on] = 255*np.clip(paint*light[:, None]+gloss[:, None], 0, 1)**(1/2.2)
        # 面の境目と外形
        edge = np.zeros((h, w), bool)
        edge[:, 1:] |= faces[:, 1:] != faces[:, :-1]
        edge[1:] |= faces[1:] != faces[:-1]
        rgb[edge] = rgb[edge]*.45
    return np.rint(rgb).astype(np.uint8), faces


def underlay(sheet, view):
    """見本の図を、寸法を合わせて下に敷く。sheet は file・mm_per_px・origin（原点の画素 x, y）。
    敷いた絵と、図の中の物の範囲（四隅の色と違う画素）を返す。"""
    with Image.open(sheet["file"]) as f:
        art = f.convert("RGBA")
    flat = Image.new("RGBA", art.size, (255, 255, 255, 255))
    flat.alpha_composite(art)
    flat = flat.convert("RGB")
    pixels = np.asarray(flat, np.int16)
    corner = np.median(np.stack([pixels[0, 0], pixels[0, -1], pixels[-1, 0], pixels[-1, -1]]), axis=0)
    body = Image.fromarray(((np.abs(pixels-corner).max(2) > 24)*255).astype(np.uint8))
    k = 1000/(view.scale*sheet["mm_per_px"])         # 画面1画素あたりの図の画素
    x, y = view.flat(np.zeros(3))
    # 画素の中心どうしを合わせる（Pillow は画素の角を0と数える）
    half = (1-k)/2
    turn = (k, 0, sheet["origin"][0]-k*x+half, 0, k, sheet["origin"][1]-k*y+half)
    size = tuple(view.size)
    fill = tuple(int(c) for c in corner)
    return (flat.transform(size, Image.Transform.AFFINE, turn, Image.Resampling.BILINEAR, fillcolor=fill),
            np.asarray(body.transform(size, Image.Transform.AFFINE, turn)) > 127)
