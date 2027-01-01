"""立体音響と聞こえ方（AU114〜121）。sound.json の "hearing" を書いた作品だけで働く。使い方は docs/立体音響.md。"""
from .presets import resolve, validate, places


def prepare(cfg, folder, world=None, spec=None, cams=None):
    from .presets import resolve
    if resolve(cfg["hearing"])["simulate"] is None: return None
    from .simulate import prepare
    return prepare(cfg, folder, world, spec, cams)
