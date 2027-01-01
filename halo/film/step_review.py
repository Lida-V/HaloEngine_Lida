"""衣装補正の前後を、3動作 x 2部位の横棒グラフ1枚で見比べる。

数値は全コマを合計した「延べ面の組」。棒は可視候補だけを表し、
全候補(active)は数字で添える。ファイルの読み書きはしない。
"""
from PIL import Image, ImageDraw

TITLE = "リダの衣装 / 動作別の交差"
MOTIONS = (("walk", "歩行"), ("run", "走行"), ("dance", "ダンス"))
PARTS = (("hem", "段4同士"), ("seam", "前と段3"))
STAGES = (("before", "補正前"), ("after", "補正後"))

SIZE = (1600, 1120)
BACKGROUND = (13, 20, 40)
CARD = (22, 32, 58)
TRACK = (39, 51, 82)
TEXT = (240, 243, 250)
MUTED = (174, 185, 209)
COLORS = {"before": (246, 164, 92), "after": (62, 207, 190)}

MARGIN = 64
CARD_TOP = 244
CARD_HEIGHT = 240
CARD_GAP = 24
PANEL_X = (304, 944)
PANEL_WIDTH = 560
LABEL_WIDTH = 92
VALUE_WIDTH = 128
BAR_WIDTH = PANEL_WIDTH - LABEL_WIDTH - VALUE_WIDTH
BAR_HEIGHT = 40
MIN_BAR = 3


def _child(mapping, key, path):
    """辞書から必須の値を取り出す。無ければ場所つきのValueError。"""
    if not isinstance(mapping, dict):
        raise ValueError(f"{path} は辞書で指定してください")
    if key not in mapping:
        raise ValueError(f"{path}.{key} がありません")
    return mapping[key]


def _count(mapping, key, path, minimum=0):
    value = _child(mapping, key, path)
    # boolはintの派生型なので、型を直接見て除く。
    if type(value) is not int or value < minimum:
        raise ValueError(f"{path}.{key} は{minimum}以上の整数で指定してください")
    return value


def _validate(records):
    """入力を検査し、描画に使う値だけの新しい辞書を返す。"""
    clean = {}
    for motion, _ in MOTIONS:
        path = f"records.{motion}"
        record = _child(records, motion, "records")
        item = {"frames": _count(record, "frames", path, 1)}
        for stage, _ in STAGES:
            stage_path = f"{path}.{stage}"
            stage_data = _child(record, stage, path)
            item[stage] = {}
            for part, _ in PARTS:
                part_path = f"{stage_path}.{part}"
                counts = _child(stage_data, part, stage_path)
                active = _count(counts, "active", part_path)
                visible = _count(counts, "visible", part_path)
                if visible > active:
                    raise ValueError(f"{part_path}.visible が active を超えています")
                item[stage][part] = {"active": active, "visible": visible}
        clean[motion] = item
    return clean


def _bar_width(value, maximum):
    """0は長さなし。0でない小さな値は、見えるよう最小幅を保証する。"""
    if value == 0:
        return 0
    return max(MIN_BAR, round(BAR_WIDTH * (value / maximum)))


def make_sheet(records):
    """3動作の補正前後を比較するRGBのImageを返す。不正な入力はValueError。"""
    data = _validate(records)
    from .video import font

    fonts = {}

    def get_font(size):
        if size not in fonts:
            fonts[size] = font(size)
        return fonts[size]

    image = Image.new("RGB", SIZE, BACKGROUND)
    draw = ImageDraw.Draw(image)

    def write(x, y, text, size, fill, width, anchor="lm"):
        """幅に収まるまで文字を縮めて描く。yは文字の縦中央。"""
        while size > 8 and draw.textlength(text, font=get_font(size)) > width:
            size -= 1
        draw.text((x, y), text, font=get_font(size), fill=fill, anchor=anchor)

    write(MARGIN, 76, TITLE, 46, TEXT, 960)
    write(MARGIN, 134, "棒と大きな数字は可視候補。単位は全コマを合計した延べ面の組。",
          23, MUTED, 1100)
    for x, (stage, label) in zip((1240, 1390), STAGES):
        draw.rounded_rectangle((x, 65, x + 23, 87), radius=5, fill=COLORS[stage])
        write(x + 34, 76, label, 25, TEXT, 106)

    # 尺度は部位ごとに1つ。3動作と補正前後のすべてで共有する。
    maxima = {
        part: max(data[motion][stage][part]["visible"]
                  for motion, _ in MOTIONS for stage, _ in STAGES)
        for part, _ in PARTS
    }
    for panel_x, (part, label) in zip(PANEL_X, PARTS):
        write(panel_x, 206, label, 30, TEXT, 220)
        scale = f"棒の右端 = {maxima[part]:,} 組" if maxima[part] else "可視候補はすべて0"
        write(panel_x + PANEL_WIDTH, 206, scale, 21, MUTED, 310, "rm")

    for index, (motion, motion_label) in enumerate(MOTIONS):
        top = CARD_TOP + index * (CARD_HEIGHT + CARD_GAP)
        item = data[motion]
        draw.rounded_rectangle(
            (MARGIN, top, SIZE[0] - MARGIN, top + CARD_HEIGHT), radius=18, fill=CARD)
        write(MARGIN + 32, top + 92, motion_label, 40, TEXT, 180)
        write(MARGIN + 32, top + 146, f"{item['frames']:,}コマ", 25, MUTED, 180)

        for panel_x, (part, _) in zip(PANEL_X, PARTS):
            bar_x = panel_x + LABEL_WIDTH
            for row, (stage, stage_label) in enumerate(STAGES):
                y = top + 56 + row * 62
                bar_top = y - BAR_HEIGHT // 2
                value = item[stage][part]["visible"]
                write(panel_x, y, stage_label, 23, MUTED, LABEL_WIDTH - 14)
                draw.rectangle((bar_x, bar_top, bar_x + BAR_WIDTH - 1,
                                bar_top + BAR_HEIGHT - 1), fill=TRACK)
                width = _bar_width(value, maxima[part])
                if width:
                    draw.rectangle((bar_x, bar_top, bar_x + width - 1,
                                    bar_top + BAR_HEIGHT - 1), fill=COLORS[stage])
                write(panel_x + PANEL_WIDTH, y, f"{value:,}", 36, COLORS[stage],
                      VALUE_WIDTH - 18, "rm")
            before = item["before"][part]["active"]
            after = item["after"][part]["active"]
            write(panel_x, top + 192, "全候補", 22, MUTED, LABEL_WIDTH - 14)
            write(bar_x, top + 192, f"補正前 {before:,} → 補正後 {after:,}",
                  22, TEXT, PANEL_WIDTH - LABEL_WIDTH)

    write(MARGIN, 1066,
          "棒の尺度は部位ごとに、3動作と補正前後で共通。左右の部位の棒の長さは比べられません。",
          21, MUTED, SIZE[0] - MARGIN * 2)
    return image
