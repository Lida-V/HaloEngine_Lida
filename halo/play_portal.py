"""VS09　移動先を独立した描画シーンに作る。準備中は元の音源と保存先を維持する。"""
from copy import copy


def prepare(current, info, *, restore=None):
    target = current._resolve_stage(info["target"])
    if target is None:
        raise FileNotFoundError(f"移動先がありません　{info['target']}")
    candidate = copy(current)
    candidate.path = target
    candidate.slot = copy(current.slot)
    candidate.slot.busy = True  # 確定前に start の合図を送らない
    candidate.bank = candidate.audio = None
    candidate.pos = current.pos.copy()
    candidate.time = 0.
    try:
        candidate.load(spawn=info.get("spawn"))
        if restore is not None:
            # 保存時の足場や空中位置は門の出現位置とは異なる。復元が済むまで元の場面を保つ。
            restore(candidate)
        elif candidate.rules and not candidate.rules.open(*candidate.pos):
            raise ValueError("移動先の出現位置へ歩いて行けません")
        candidate.slot = current.slot
        candidate.bank.quiet(current.bank.mute)
        return candidate
    except Exception:
        if candidate.bank is not None:
            candidate.bank.close()
        current.st.R._bind()
        raise


def enter(current, candidate):
    """新しい場面が完成してから共有の発音機器を引き渡す。"""
    live = bool(current.bank.d)
    current.bank.close()
    if live:
        try:
            candidate.bank.connect()
            candidate.bank.quiet(candidate.bank.mute)
            from .acoustics.device_state import attach_registered
            attach_registered(candidate.bank)
            if candidate.audio:
                candidate.audio.attach(candidate.bank)
        except (OSError, RuntimeError) as exc:
            candidate.bank.close()
            candidate.bank.notes.append(f"移動先で音を開始できません　{exc}")
    current.__dict__.update(vars(candidate))
    current.happen("start")
