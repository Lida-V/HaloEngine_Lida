"""完成した人物と物理計算の接続を調べる。時間を進めず、動作の合否と分ける。"""
from collections import Counter
from ..move.chains import indices
from ..move.sway import resolve_kind
from ..modifiers import cloth_keys


def inspect(stage, target):
    base = stage.base
    ipc = bool((stage.spec.get("physics") or {}).get("ipc"))
    errors = []
    kinds = Counter()
    try:
        indices(base.rig, base.chains)
        kinds.update(resolve_kind(c.get("kind", "cloth")) for c in base.chains)
    except ValueError as e:
        errors.append(str(e))
    contacts = 0
    if ipc and not errors:
        from ..move.contact import bindings
        try:
            contacts = len(bindings(base)[0])
        except ValueError as e:
            errors.append(str(e))
    corrections = dict(zip(("shot", "split", "fold"), map(len, cloth_keys(base))))
    return dict(target=target, phase="bindings", chains=len(base.chains), kinds=dict(kinds),
                ipc=ipc, contact_chains=contacts, fit_parts=stage.fit_parts, corrections=corrections,
                trimmed=stage.trimmed, errors=errors)
