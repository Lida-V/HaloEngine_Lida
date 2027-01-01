# Copyright (c) 2026 Lida
"""色、UV、回転とたわみを独立して直せる風車。"""
import base64
from io import BytesIO
import math


def linen():
    from PIL import Image
    image = Image.new("RGB", (64, 128), (255, 238, 190))
    for y in range(128):
        for x in range(64):
            if x < 3 or x >= 61 or y < 4 or y >= 124 or y in range(91, 97) or y in range(102, 115):
                image.putpixel((x, y), (184, 51, 26))
    stream = BytesIO()
    image.save(stream, "PNG")
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode("ascii")


def column(rings, bottom, top, axis=None):
    vertices, faces, materials = [], [], []
    n = 16
    for k, (z, r, color) in enumerate(rings):
        for i in range(n):
            a = (i-.5)*2*math.pi/n
            x, y = round(r*math.sin(a), 7), round(-r*math.cos(a), 7)
            vertices.append([x, y, z] if axis is None else [x, -z, y+axis])
            if k:
                a, b = (k-1)*n+i, (k-1)*n+(i+1)%n
                faces.append([a, b, b+n, a+n])
                window = (k == 3 and i == 0) or (k == 5 and i % 4 == 0)
                materials.append("紺" if axis is None and window and color == "壁" else color)
    faces.extend([list(reversed(range(n))), list(range(len(vertices)-n, len(vertices)))])
    materials.extend([bottom, top])
    return dict(vertices=vertices, faces=faces, materials=materials, bone="土台")


def example():
    height = 1.46
    tower = column([(0,.55,""), (.10,.55,"紺"), (.15,.49,"真鍮"), (.58,.44,"壁"),
                    (.83,.41,"壁"), (1.06,.38,"壁"), (1.23,.36,"壁"),
                    (1.27,.44,"紺"), (1.31,.44,"真鍮"), (1.34,.44,"紺")], "紺", "紺")
    roof = column([(1.34,.49,""), (1.39,.49,"紺"), (1.60,.33,"赤"),
                   (1.80,.08,"赤"), (1.84,.06,"真鍮"), (1.91,.04,"真鍮")], "紺", "真鍮")
    hub = column([(.21,.07,""), (.54,.07,"紺"), (.55,.12,"真鍮"),
                  (.64,.12,"紺"), (.67,.09,"真鍮"), (.70,.055,"赤")], "紺", "真鍮", height)
    hub["bone"] = "軸"
    spars = dict(vertices=[], faces=[], materials=[], bone="軸")
    cloth = dict(vertices=[], faces=[], materials=[], uv=[], morphs={"風":[]},
                 weights={"軸":[], "先端":[]}, steps=[
                     dict(id="weave", op="subdiv", scheme="linear", targets=["film"])])
    for blade in range(4):
        a = math.radians(31+90*blade)
        c, s = math.cos(a), math.sin(a)

        def point(r, u, depth):
            return [round(c*u+s*r, 7), -depth, round(height+c*r-s*u, 7)]

        start = len(spars["vertices"])
        for r in (.02, 1.11):
            for u, d in [(-.022, .565), (.022, .565), (.022, .61), (-.022, .61)]:
                spars["vertices"].append(point(r, u, d))
        for f in [[0,1,2,3], [7,6,5,4], [1,0,4,5], [2,1,5,6], [3,2,6,7], [0,3,7,4]]:
            spars["faces"].append([i+start for i in f])
            spars["materials"].append("木")
        for j in range(5):
            t = j/4
            for i in range(3):
                u = i/2
                cloth["vertices"].append(point(.26+.81*t, .018+u*(.14+.12*t), .59))
                cloth["uv"].append([u, t])
                cloth["morphs"]["風"].append([0, -.085*4*u*(1-u)*t, 0])
                cloth["weights"]["先端"].append(u*t)
                cloth["weights"]["軸"].append(1-u*t)
                if i and j:
                    k = len(cloth["vertices"])-1
                    cloth["faces"].append([k-4, k-3, k, k-1])
                    cloth["materials"].append("帆布")
    angles = [math.pi*i/8 for i in range(9)]
    return dict(palette={
        "紺": dict(color=[.018,.06,.105]), "真鍮": dict(color=[.93,.52,.13], metallic=.65, roughness=.27),
        "壁": dict(color=[.94,.83,.65]), "赤": dict(color=[.75,.065,.035]),
        "木": dict(color=[.17,.052,.018]), "帆布": dict(texture=linen(), double_sided=True)},
        bones={"土台": dict(position=[0,0,0]), "軸": dict(parent="土台", position=[0,-.59,height]),
               "先端": dict(parent="軸", position=[0,-.59,height])},
        parts={"塔": tower, "屋根": roof, "回転軸": hub, "骨組み": spars, "帆": cloth},
        clips={"風車": dict(times=[i*.5 for i in range(9)],
                        rotations={"軸": [[0, round(math.sin(a), 12), 0, round(math.cos(a), 12)] for a in angles]},
                        translations={"先端": [[0, -.04*(i%2), 0] for i in range(9)]},
                        morphs={"帆": {"風": [0,1,.35,.7,0,1,.35,.7,0]}})})
