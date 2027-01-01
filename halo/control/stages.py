"""VS11　ホスト・参加端末がそれぞれ手元の作品から作る場面一覧。"""
from pathlib import Path
import json

from .. import game


class Stages:
    def __init__(self, entry, spec):
        self.paths = [Path(entry).resolve()]
        self.index = 0
        self.links = []
        self.games = []
        self.manifest = []
        # 往復する門や、異なる場面から同じ名前で参照する門も扱う。
        checks = []
        for path in self.paths:
            doc = json.loads(path.read_text("utf-8-sig"))
            raw = doc.get("game", doc)
            if not self.games and raw != spec:
                raise ValueError("読み込んだゲームと開始場面が違います")
            checked = game.check(raw)
            checks.append(checked)
            links = {}
            for portal in checked.get("portals", ()):
                name = portal["target"]
                if not name:
                    continue
                target = (path.parent / name).resolve()
                if target.is_dir():
                    target = (target / "project.json").resolve()
                if not target.is_file() or target.suffix.lower() != ".json":
                    raise ValueError(f"移動先が見つかりません　{name}")
                if target not in self.paths:
                    self.paths.append(target)
                links[name] = self.paths.index(target)
            self.links.append(links)
            self.games.append(raw)
            self.manifest.append([doc, links])
        # 開始前に全経路を検査。移動中にホストだけが新しい場面を選ぶのを防ぐ。
        rules = [game.Rules(g) for g in checks]
        for source, links in zip(checks, self.links):
            for portal in source.get("portals", ()):
                name = portal["target"]
                if name:
                    dest = links[name]
                    spawn = portal.get("spawn") or checks[dest]["start"]
                    if not rules[dest].open(*spawn):
                        raise ValueError(f"{name}: 移動先の出現位置へ歩いて行けません")

    def __call__(self, target, info):
        self.index = self.links[self.index][target]
        return self.games[self.index]

    def resume(self, records):
        self.index = 0
        for e in records:
            if e["kind"] == "stage_changed":
                self(e["payload"]["target"], None)

    @property
    def path(self):
        return self.paths[self.index]
