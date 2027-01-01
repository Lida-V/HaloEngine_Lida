"""人物名は完成した作品に対して使う。素体の共用だけでは同一人物にならない。"""
import json
from pathlib import Path

LIDA = Path(__file__).resolve().parents[1] / "projects/lida"
REQUIRED = {"Halo_Hair", "背中の羽.L", "背中の羽.R", "冠.金具", "胴着", "長手袋",
            "段1", "段2", "段3", "段4", "前垂れ"}


def is_lida(project, *, data=None):
    """原本か、同じ髪・飾り・衣装を持つ複製。制作中は読み取り済みの設計を照合する。"""
    project = Path(project)
    def read(name):
        return json.loads(data[name] if data is not None else (project.parent/name).read_bytes())
    try:
        character = read("project.json").get("character")
        if not isinstance(character, dict):
            return False
        if "from" in character:
            if set(character) != {"from"} or not isinstance(character["from"], str):
                return False
            path = Path(character["from"])
            if not path.is_absolute():
                path = LIDA.parent/path
            if project.parent.resolve() == path.resolve() or project.parent.resolve() == LIDA.resolve():
                return False
            return path.resolve() == LIDA.resolve() and is_lida(LIDA/"project.json")
        if (character.get("base") != "lida_face" or character.get("hair") != {"style":"none"}
                or character.get("outfit") != {"type":"none"}):
            return False
        if character != json.loads((LIDA/"project.json").read_bytes())["character"]:
            return False
        hair = read("hair.json")
        if not hair.get("locks") or [t[0] for t in hair["paint"]["tones"]] != [
                "#62565f", "#93868f", "#c8bbc2", "#e8dfe1", "#f6f0ef", "#fefdfb"]:
            return False
        if not {"背中の羽", "冠"} <= {x["名"] for x in read("deco.json")["飾り"]}:
            return False
        names = {"hair.json", "deco.json", "form.json", "edits.json", "outline.json", "shoes.json",
                 "body.json", "mesh.json", "loops.json", "bends.json", "expressions.json", "luster.json"}
        clothes = {p.relative_to(LIDA).as_posix() for p in (LIDA/"models").glob("*.json")}
        if not {"models/02_スカート.json", "models/10_胴着.json", "models/40_腕.json"} <= clothes:
            return False
        actual = ({n for n in data if n.startswith("models/") and n.endswith(".json")} if data is not None
                  else {p.relative_to(project.parent).as_posix() for p in (project.parent/"models").glob("*.json")})
        if actual != clothes:
            return False
        if data is None and project.parent.resolve() == LIDA.resolve():
            return all((LIDA/n).is_file() for n in names)
        return all(read(name) == json.loads((LIDA/name).read_bytes()) for name in sorted(names | clothes))
    except (OSError, KeyError, IndexError, TypeError, ValueError, AttributeError):
        return False


def require_lida(project, *, data=None):
    if not is_lida(project, data=data):
        raise ValueError("対象の人物はリダではありません。髪・冠・翼・衣装が揃った projects/lida を指定してください")


def retired_sample(character):
    """旧見本の組み合わせだけ。独自人物が素体を共用しても置き換えない。"""
    if character.get("base") != "lida_face" or "from" in character:
        return False
    hair, outfit = character.get("hair", {}), character.get("outfit", {})
    if not isinstance(hair, dict) or not isinstance(outfit, dict):
        return False
    if set(character) <= {"base", "hair", "outfit"}:
        if hair in ({}, {"style":"long"}) and outfit in ({}, {"type":"dress"}):
            return True
        if hair == {"style":"bob"} and outfit == {"type":"bodysuit"}:
            return True
    if set(character) <= {"base", "hair", "outfit", "eyes"} and hair == {"style":"bob", "color":"#403047", "tip":"#91556a"}:
        return outfit == {"type":"dress", "main":"#264953", "sub":"#f4eede", "accent":"#d59b52"}
    return (set(character) <= {"base", "body", "hair", "outfit"}
            and hair.get("style")=="ponytail" and hair.get("color")=="#efe8eb"
            and outfit.get("type")=="bodysuit" and outfit.get("main")=="#283961")
