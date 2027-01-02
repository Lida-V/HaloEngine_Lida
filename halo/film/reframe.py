# Copyright (c) 2027 Lida
"""Shot-local offsets. The camera is solved in the original blocking space."""
import math

LIMITS = dict(yaw=(-180, 180), pitch=(-85, 85), distance=(.15, 5),
              x=(-1, 1), y=(-1, 1), roll=(-90, 90), lens=(8, 400))
DEFAULT = dict(yaw=0, pitch=0, distance=1, x=0, y=0, roll=0, lens=0)
ACTOR = dict(dx=(-10, 10), dy=(-10, 10), turn=(-180, 180))
MODES = ("follow", "fixed", "path")


def validate(layer):
    def numbers(row, bounds):
        if not isinstance(row, dict) or row.keys() - bounds.keys():
            raise ValueError("camera.reframe: unknown control")
        for k, v in row.items():
            if type(v) not in (int, float) or not bounds[k][0] <= v <= bounds[k][1]:
                if k == "lens" and type(v) in (int, float) and v == 0:
                    continue
                raise ValueError(f"camera.reframe.{k}: {bounds[k]}")
    if not isinstance(layer, dict) or layer.keys() - {
            "enabled", "mode", "at", "start", "end", "actor", "note", "arrow", "projection"}:
        raise ValueError("camera.reframe: invalid layer")
    if (type(layer.get("enabled", True)) is not bool or layer.get("mode", "follow") not in MODES
            or not isinstance(layer.get("note", ""), str)):
        raise ValueError("camera.reframe: invalid mode, note or enabled")
    numbers({"at": layer.get("at", 0)}, {"at": (0, 1)})
    from .optics import TYPES
    if layer.get("projection", "normal") not in TYPES:
        raise ValueError("camera.reframe.projection")
    if "arrow" in layer:
        arrow = layer["arrow"]
        if not isinstance(arrow, dict) or set(arrow) != {"x0","y0","x1","y1","at"}:
            raise ValueError("camera.reframe.arrow")
        numbers(arrow, dict.fromkeys(arrow, (0, 1)))
    numbers(layer.get("actor", {}), ACTOR)
    for key in ("start", "end"):
        numbers(layer.get(key, {}), LIMITS)


def active(shot):
    layer = (shot.get("camera") or {}).get("reframe", {})
    return layer if layer.get("enabled", True) else {}


def placed(shot):
    actor = active(shot).get("actor", {})
    if not any(actor.values()):
        return shot
    x, y, *rest = shot.get("place", (0, 0))
    return dict(shot, place=[x + actor.get("dx", 0), y + actor.get("dy", 0), *rest],
                turn=shot.get("turn", 0) + actor.get("turn", 0))


def original_space(shot, anchors, height):
    """Remove the extra rigid transform for tracking only. Preserve the real FX anchors."""
    import numpy as np
    actor = active(shot).get("actor", {})
    if not any(actor.values()):
        return anchors
    angle = actor.get("turn", 0)
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    x, y = shot["place"][:2]
    a, b = x - actor.get("dx", 0), y - actor.get("dy", 0)
    origin = [x, y, height(x, y)]
    dest = [a, b, height(a, b)]
    result = anchors.copy()
    for k, value in anchors.items():
        if k == "facing":
            result[k] = value - angle
        elif np.ndim(value) == 2 and value.shape[-1] == 3:
            result[k] = (value - origin) @ [[c, -s, 0], [s, c, 0], [0, 0, 1]] + dest
    return result


def apply(cam, layer, height):
    """Orbit around the shot target. Pan in picture fractions, preserving original shake/roll."""
    import numpy as np
    from scipy.spatial.transform import Rotation
    from .camera import ROOM, tan_half
    mode = layer.get("mode", "follow")
    if mode != "follow":
        i = round(layer.get("at", 0) * (cam.n - 1))
        for name in ("eye", "view", "point", "want", "height", "lens"):
            setattr(cam, name, np.repeat(getattr(cam, name)[i:i+1], cam.n, axis=0))
    start = DEFAULT | layer.get("start", {})
    end = start | layer.get("end", {}) if mode == "path" else start
    if start == end == DEFAULT:
        return cam
    t = np.linspace(0, 1, cam.n)
    w = t * t * (3 - 2 * t)
    def value(k):
        a, b = start[k], end[k]
        if k == "lens":
            a, b = a or cam.lens, b or cam.lens
        return a + (b - a) * w
    cam.lens = value("lens")
    axes = cam.view[:, :3, :3].copy()
    yaw = Rotation.from_euler("z", value("yaw")[:, None], degrees=True)
    pitch = Rotation.from_rotvec(-np.radians(value("pitch"))[:, None] * axes[:, 0])
    orbit = yaw * pitch
    offset = orbit.apply(cam.eye - cam.point) * value("distance")[:, None]
    roll = Rotation.from_euler("z", value("roll")[:, None], degrees=True)
    axes = roll.as_matrix() @ axes @ orbit.inv().as_matrix()
    span = 2 * np.linalg.norm(offset, axis=1) * tan_half(cam.lens)
    shift = span[:, None] * (axes[:, 1] * value("y")[:, None]
                            - axes[:, 0] * (cam.aspect * value("x"))[:, None])
    cam.point = cam.point + shift
    cam.eye = cam.point + offset
    lift = np.maximum(0, [height(x, y) + ROOM - z for x, y, z in cam.eye])
    if lift.max() > 0:
        cam.notes.append(f"Reframe: ground clearance +{lift.max():.3f} m")
        cam.eye[:, 2] += lift
        cam.point[:, 2] += lift
    cam.view[:, :3, :3] = axes
    cam.view[:, :3, 3] = -np.einsum("nij,nj->ni", axes, cam.eye)
    return cam

def with_layer(shot, layer):
    camera = dict(shot.get("camera") or {})
    if layer is None:
        camera.pop("reframe", None)
    else:
        validate(layer)
        camera["reframe"] = layer
    return camera


def preview_worker(spec, folder, size, index, simulation, requests, results):
    """Keep GPU resources on one worker. Only the latest scrub request matters."""
    from copy import deepcopy
    from .. import drawn
    from PIL import Image
    stage = None
    plan = None
    previous = None
    try:
        while True:
            item = requests.get()
            while item is not None and not requests.empty():
                item = requests.get()
            if item is None:
                break
            serial, layer, frame = item
            try:
                if stage is None:
                    stage = drawn.Stage(spec, folder)
                    stage.sim_override = simulation
                if plan is None or previous != layer:
                    shots = deepcopy(spec["movie"]["shots"])
                    shots[index]["camera"] = with_layer(shots[index], layer)
                    plan = None
                    plan = stage.plan(shots, spec["movie"]["fps"], size)
                    previous = layer
                cam = plan.cams[index]
                rgb = stage.draw(plan, cam.start + frame)
                results.put((serial, Image.fromarray(rgb.copy()),
                             f"f {frame}    {cam.lens[frame]:.1f} mm    " + "  ".join(cam.notes)))
            except Exception as exc:
                results.put((serial, None, str(exc)))
    finally:
        if stage is not None and stage.R is not None:
            stage.R.clear()


def open_editor(desk, review=None):
    import json
    import queue
    import threading
    import tkinter as tk
    from tkinter import ttk, messagebox
    from PIL import ImageTk
    from .camera import shot_frames
    from .studio import ROOT, _t
    model, index = desk.model, desk.selected
    if not model.shots:
        return
    if desk.playing:
        desk.toggle_play()
    try:
        spec = model.validate()
        simulation = desk._sim_plan()
    except Exception as exc:
        if review is not None:
            raise
        desk.status_var.set(str(exc))
        return
    shot = model.shots[index]
    old = (shot.get("camera") or {}).get("reframe", {})
    start, count = shot_frames(model.shots, model.fps)[index]
    here = desk.playhead - start
    if not 0 <= here < count:
        here = 0
    win = tk.Toplevel(desk.root)
    win.title(f'{index+1:02d}  /  {shot.get("name", "")}   ·   ' + _t("構図メモ", "Reframe", "构图备注"))
    if review is None:
        win.transient(desk.root)
    win.grab_set()
    left = ttk.Frame(win, padding=12)
    left.pack(side="left", fill="both", expand=True)
    panel = ttk.Frame(win, padding=12)
    panel.pack(side="right", fill="y")
    w, h = model.size
    scale = min(max(200, min(800, win.winfo_screenwidth() - 430))/w,
                min(450, max(160, win.winfo_screenheight() - (410 if review else 300)))/h)
    if review:
        ttk.Label(left, text=review["question"], wraplength=max(340, int(w*scale))).pack()
    width, height = [max(2, int(x * scale / 2) * 2) for x in (w, h)]
    canvas = tk.Canvas(left, width=width, height=height, bg="#10141c", highlightthickness=0)
    canvas.pack(pady=5)
    status = tk.StringVar(win)
    enabled = tk.BooleanVar(win, old.get("enabled", True))
    grid = tk.BooleanVar(win, True)
    frame = tk.IntVar(win, here)
    at = tk.IntVar(win, round(old.get("at", here/max(1, count-1)) * (count-1)))
    mode = tk.StringVar(win, old.get("mode", "follow"))
    endpoint = tk.StringVar(win, "start")
    first = DEFAULT | old.get("start", {})
    rows = {key: {k: tk.StringVar(win, str(v)) for k, v in row.items()}
            for key, row in (("start", first), ("end", first | old.get("end", {})),
                             ("actor", dict.fromkeys(ACTOR, 0) | old.get("actor", {})))}
    arrow = dict(old.get("arrow", {}))
    note = tk.Text(panel, width=32, height=2, wrap="word", undo=True, bg="#202530",
                   fg="#fafafa", insertbackground="white", relief="flat", padx=6, pady=4)
    note.insert("1.0", old.get("note", ""))
    tasks, results = queue.Queue(), queue.Queue()
    serial = 0
    displayed = -1
    pending = None
    def read():
        data = {key: {k: float(v.get()) for k, v in row.items()} for key, row in rows.items()}
        data["projection"] = TYPES[projection.current()]
        data.update(enabled=enabled.get(), mode=mode.get(), at=at.get()/max(1, count-1),
                    note=note.get("1.0", "end-1c"))
        if arrow:
            data["arrow"] = arrow.copy()
        validate(data)
        return data

    def request(*_):
        nonlocal serial, pending
        serial += 1
        if pending:
            win.after_cancel(pending)
        def send():
            nonlocal pending
            pending = None
            try:
                layer = read()
                status.set(_t("実描画中…", "Rendering…", "渲染中…"))
                tasks.put((serial, layer, frame.get()))
            except ValueError as exc:
                status.set(str(exc))
        pending = win.after(180, send)

    def guides():
        canvas.delete("guide")
        if grid.get():
            for f in (1/3, 2/3):
                canvas.create_line(width*f, 0, width*f, height, fill="#eeeeee", dash=(3, 5), tags="guide")
                canvas.create_line(0, height*f, width, height*f, fill="#eeeeee", dash=(3, 5), tags="guide")

        if arrow and frame.get() == round(arrow["at"] * (count-1)):
            canvas.create_line(width*arrow["x0"], height*arrow["y0"],
                               width*arrow["x1"], height*arrow["y1"], fill="#ffb228",
                               arrow="last", width=4, arrowshape=(14,18,6), tags="guide")

    def clear_arrow():
        arrow.clear()
        guides()

    def poll():
        nonlocal timer, displayed
        while not results.empty():
            token, image, msg = results.get()
            if token == serial:
                status.set(msg)
                canvas.delete("all")
                if image is not None:
                    displayed = token
                    canvas.photo = ImageTk.PhotoImage(image, master=win)
                    canvas.create_image(0, 0, image=canvas.photo, anchor="nw")
                    guides()
        timer = win.after(60, poll)

    timer = None
    def close():
        win.after_cancel(timer)
        if pending:
            win.after_cancel(pending)
        tasks.put(None)
        win.destroy()

    def commit(remove=False):
        try:
            camera = with_layer(shot, None if remove else read())
        except ValueError as exc:
            messagebox.showerror("Reframe", str(exc), parent=win)
            return
        model.update_shot(index, {"camera": camera})
        desk._live_frame_cache = None
        desk.refresh()
        close()

    def packet():
        return dict(format="halo_reframe_v1", shot=index+1, name=shot.get("name"),
                          start_frame=start, frames=count, fps=model.fps, size=model.size,
                          camera=with_layer(shot, read()), place=shot.get("place", [0, 0]),
                          turn=shot.get("turn", 0),
                          units="at: normalized frame, angles: deg, lens: mm (0 inherits), distance: ratio, x/y: image fractions right/down, dx/dy: world metres. path: smoothstep start to end on frozen view. arrow: note only, normalized top-left to bottom-right coordinates at normalized frame")

    def copy():
        try:
            data = packet()
            win.clipboard_clear()
            win.clipboard_append(json.dumps(data, ensure_ascii=False, indent=2))
            status.set(_t("AI用の指示をコピーしました", "Copied shot instructions", "已复制 AI 镜头指令"))
        except ValueError as exc:
            status.set(str(exc))

    def bar(parent):
        row = ttk.Frame(parent)
        row.pack(fill="x", pady=3)
        return row

    def button(row, text, action):
        ttk.Button(row, text=text, command=action, width=11).pack(side="left", padx=2)

    def select(key):
        endpoint.set(key)
        for k, widget in fields.items():
            widget.configure(textvariable=rows[key][k])
        if mode.get() == "path":
            frame.set(0 if key == "start" else count-1)
        request()

    def freeze():
        at.set(frame.get())
        if mode.get() == "follow":
            mode.set("fixed")
        request()

    tk.Scale(left, variable=frame, orient="horizontal", to=count-1, command=request,
             bg="#10141c", fg="#eeeef2", troughcolor="#303644", highlightthickness=0,
             activebackground="#f7b950", relief="flat").pack(fill="x")
    row = bar(left)
    button(row, _t("基準コマに", "Set pivot", "设为基准帧"), freeze)
    ttk.Label(row, textvariable=at).pack(side="left", padx=6)
    ttk.Checkbutton(row, text=_t("補正 ON", "Enabled", "启用修正"), variable=enabled, command=request).pack(side="left")
    ttk.Checkbutton(row, text=_t("三分割", "Thirds", "三分线"), variable=grid, command=guides).pack(side="left")
    row = bar(left)
    ttk.Label(row, text=_t("Ctrl＋ドラッグで指示矢印", "Ctrl-drag for a note arrow", "Ctrl+拖动绘制指示箭头")).pack(side="left")
    button(row, _t("矢印を消す", "Clear arrow", "清除箭头"), clear_arrow)
    def find_arrow():
        if arrow:
            frame.set(round(arrow["at"] * (count-1)))
            request()
    button(row, _t("矢印のコマ", "Go to arrow", "跳至箭头帧"), find_arrow)
    ttk.Label(left, text=_t("ドラッグで移動  /  Shift＋ドラッグで回転  /  ホイールで距離",
                            "Drag to pan   /   Shift-drag to orbit   /   Scroll to dolly",
                            "拖动平移  /  Shift+拖动旋转  /  滚轮缩放距离"), wraplength=max(width, 330)).pack()
    ttk.Label(left, textvariable=status, wraplength=max(width, 330)).pack(pady=5)
    row = bar(panel)
    for key, label in zip(MODES, (_t("元の動き", "Original", "原始运动"), _t("固定", "Fixed", "固定"), _t("パス", "Path", "路径"))):
        ttk.Radiobutton(row, text=label, variable=mode, value=key, command=lambda: select("start")).pack(side="left")
    row = bar(panel)
    for key, label in (("start", _t("始点", "Start", "起点")), ("end", _t("終点", "End", "终点"))):
        ttk.Radiobutton(row, text=label, variable=endpoint, value=key,
                        command=lambda k=key: (mode.set("path") if k=="end" else None, select(k))).pack(side="left")
    def duplicate():
        for k, v in rows["start"].items():
            rows["end"][k].set(v.get())
        mode.set("path")
        select("end")
    button(row, _t("始→終 コピー", "Start → end", "起点→终点"), duplicate)
    fields = {}
    labels = ("Orbit °", "Pitch °", "Dolly ×", "X", "Y", "Roll °", "Lens mm · 0 auto", "X m", "Y m", "Turn °")
    ja = ("回り込み °", "俯仰 °", "距離 ×", "画面 横", "画面 縦", "傾き °", "レンズ mm", "左右 X m", "奥行 Y m", "向き °")
    zh = ("环绕 °", "俯仰 °", "距离 ×", "画面 X", "画面 Y", "横滚 °", "镜头 mm", "左右 X m", "纵深 Y m", "朝向 °")
    for k, label, jp, zht in zip([*DEFAULT, *ACTOR], labels, ja, zh):
        label = _t(jp, label, zht)
        if k == "dx":
            ttk.Label(panel, text=_t("主役の配置差分  /  このカットのみ", "Lead actor  /  this shot", "主角位置偏移  /  仅当前镜头")).pack(pady=4)
        row = bar(panel)
        ttk.Label(row, text=label, width=18).pack(side="left")
        control = ttk.Entry(row, width=10, textvariable=rows["actor" if k in ACTOR else "start"][k])
        control.pack(side="left")
        if k not in ACTOR:
            fields[k] = control
    row = bar(panel)
    for mm in (0, 8, 16, 24, 35, 50, 85, 135):
        ttk.Button(row, width=3, text=mm or "0",
                   command=lambda v=mm: rows[endpoint.get()]["lens"].set(v)).pack(side="left")
    from .optics import TYPES
    row = bar(panel)
    ttk.Label(row, text=_t("投影方式", "Projection", "投影方式")).pack(side="left")
    projection = ttk.Combobox(row, state="readonly", width=20, values=[
        _t("通常", "Normal", "正常"), _t("魚眼・等距離", "Fisheye", "鱼眼・等距"), _t("円周魚眼", "Circular fisheye", "圆形鱼眼"),
        _t("魚眼・立体射影", "Stereographic", "鱼眼・球极投影"), _t("円筒", "Cylindrical", "柱面投影")])
    projection.current(TYPES.index(old.get("projection", "normal")))
    projection.pack(side="right")
    projection.bind("<<ComboboxSelected>>", request)
    ttk.Label(panel, text=_t("演出メモ", "Direction notes", "演出备注")).pack(anchor="w")
    note.pack(fill="x")
    row = bar(panel)
    button(row, _t("AI用コピー", "Copy AI", "复制 AI 指令"), copy)
    if review is None:
        button(row, _t("補正を外す", "Remove", "移除修正"), lambda: commit(True))
        row = bar(panel)
        button(row, _t("キャンセル", "Cancel", "取消"), close)
        button(row, _t("適用", "Apply", "应用"), commit)
    else:
        button(row, _t("返事せず閉じる", "Dismiss", "直接关闭"), close)
        def respond(choice):
            try:
                if displayed != serial:
                    status.set(_t("最新の試写が表示されてから返事を選んでください", "Wait for the current preview", "请等待当前预览渲染完成"))
                    return
                model.check_saved()
                review["answer"] = dict(choice=choice, frame=frame.get(), **packet())
            except (ValueError, OSError) as exc:
                status.set(str(exc))
                return
            close()
        row = bar(left)
        for i, choice in enumerate(review["choices"]):
            ttk.Button(row, text=choice, command=lambda v=choice: respond(v)).grid(
                row=i//2, column=i%2, padx=4, pady=2)
        ttk.Label(left, text=_t("返事と調整値だけを返します。作品は保存しません。",
                               "Reply with settings. Project stays unchanged.",
                               "仅返回选择与参数调整值，不修改项目文件。")).pack()
    drag = {}
    def down(e):
        drag.clear()
        if e.state & 4:
            drag.update(arrow=True, x=e.x/width, y=e.y/height)
            return
        try:
            drag.update(x=e.x, y=e.y, values={k: float(v.get()) for k,v in rows[endpoint.get()].items()})
        except ValueError:
            drag.clear()

    def set_value(k, v):
        lo, hi = LIMITS[k]
        rows[endpoint.get()][k].set(round(max(lo, min(hi, v)), 4))

    def move(e):
        if drag.get("arrow"):
            arrow.update(x0=drag["x"], y0=drag["y"], x1=min(1,max(0,e.x/width)),
                         y1=min(1,max(0,e.y/height)), at=frame.get()/max(1,count-1))
            guides()
        elif drag:
            dx, dy = (e.x-drag["x"])/width, (e.y-drag["y"])/height
            for k, delta in ((("yaw", dx*180), ("pitch", dy*90)) if e.state & 1 else (("x", dx), ("y", dy))):
                set_value(k, drag["values"][k] + delta)

    def wheel(e):
        try:
            d = float(rows[endpoint.get()]["distance"].get())
            set_value("distance", d * (.9 if e.delta > 0 or e.num == 4 else 1/.9))
        except ValueError:
            pass

    canvas.bind("<ButtonPress-1>", down)
    canvas.bind("<B1-Motion>", move)
    for event in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
        canvas.bind(event, wheel)
    for row in rows.values():
        for v in row.values():
            v.trace_add("write", request)
    win.bind("<<WithdrawReview>>", lambda e: close())
    win.protocol("WM_DELETE_WINDOW", close)
    win.bind("<Escape>", lambda e: close())
    folder = model.path.parent if model.path else ROOT
    threading.Thread(target=preview_worker, daemon=True,
                     args=(spec, folder, (width, height), index, simulation, tasks, results)).start()
    request()
    poll()
    return win
