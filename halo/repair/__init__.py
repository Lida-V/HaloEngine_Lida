# Copyright (c) 2026 Lida
"""立ち姿の網目（mesh.json）・曲げ崩れ（bends.json）・表情の崩れ（expressions.json）の直しを、まとめて点検し、足りない分を直す。

    python -m halo.repair projects/<名前>            記録した直しが、今の形で効いているかの点検
    python -m halo.repair projects/<名前> --mend     効かない直し・悪くしている直しを外し、足りない直しを、立ち姿 → 曲げ → 表情の順に探して書く
    python -m halo.repair projects/<名前> --undo     --mend を始める前の直しへ戻す

直しは、場所（真顔・立ち姿の位置）で覚えている。後から体や顔の形を変えると、場所がずれて効かなくなったり、よい所を悪くしたりするので、形を変えたら点検する。"""
