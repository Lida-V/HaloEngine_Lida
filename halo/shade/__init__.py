# Copyright (c) 2026 Lida
"""トゥーンの影の形を、法線の編集で整える。点は動かさない。
    from halo.shade import face_edit, hair_edit
    e = face_edit(base); e.bake()            # base.face の N と Nk を入れる。表情と骨の回転は描画側が付いて行かせる
    base.add(caster(base, e))               # 顔の落ち影も代理に替える（顔の材質の shadow を False にする）
顔の材質の sphere は 0 にして使う。e.apply(R, V) は表情ごとに解き直す比べ用。"""
from .proxy import Proxy
from .edit import NormalEdit, face_edit, hair_edit, caster, FACE
from . import measure, nose
