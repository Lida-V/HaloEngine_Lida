"""指定順の入力と、その直後の姿勢・位置を実時間ゲームで照合する。"""
import math

from .plan import GameReviewError

FPS = 60
KEYS = {"forward":"W","backward":"S","left":"A","right":"D"}
MINIMUM = {"walk":.25,"run":.25,"wait":.25,"jump":1.5}


def _frames(seconds,minimum):
    if (type(seconds) not in (int,float) or not minimum<=seconds<=30
            or abs(seconds-round(seconds*FPS)/FPS)>1.e-8):
        raise GameReviewError(f"操作の秒数は{minimum}〜30秒、{FPS}fpsの整数コマで指定してください")
    return round(seconds*FPS)


def validate(controls,seconds):
    """区間ごとに整数コマ。合計だけを丸めて操作時刻をずらさない。"""
    expected = _frames(seconds,1)
    if type(controls) is not list or not 1<=len(controls)<=120:
        raise GameReviewError("controls は操作順に1〜120件の配列で指定してください")
    total = 0
    for item in controls:
        if (type(item) is not dict or not {"action","seconds"}<=item.keys()
                or type(item["action"]) is not str or item["action"] not in MINIMUM):
            raise GameReviewError("操作には action（walk、run、wait、jump）と seconds が必要です")
        action = item["action"]
        if item.keys()-{"action","seconds"}:
            if (action not in ("walk","run") or item.keys()-{"action","seconds","direction"}
                    or item.get("direction") not in tuple(KEYS)):
                raise GameReviewError("移動方向は walk と run の direction に forward、backward、left、right を指定してください")
        total += _frames(item["seconds"],MINIMUM[action])
    if total!=expected:
        raise GameReviewError("ゲームの全体秒数が操作区間の合計と一致しません")


class Monitor:
    """play.run のコールバック k は入力 k の直前。最終 k でも直前の結果を記録。"""
    def __init__(self,controls,frames):
        validate(controls,frames/FPS)
        self.rows = []
        start = 0
        for item in controls:
            stop = start+round(item["seconds"]*FPS)
            self.rows.append(dict(item,start=start,stop=stop,inputs=0,samples=0,
                                  jump_inputs=[],jump_starts=[],lag_frames=None))
            start = stop
        self.index = 0
        self.active = False

    def tick(self,k,i,g,pose_z):
        if self.index>=len(self.rows):
            return
        row = self.rows[self.index]
        active = g.clips.air is not None
        if k>row["start"]:
            self._observe(row,k,g,pose_z,active)
            if k==row["stop"]:
                self.index += 1
                if self.index==len(self.rows):
                    return
                row = self.rows[self.index]
        self.active = active
        action = row["action"]
        if k==row["start"]:
            self.origin = g.pos.copy()
            self.base = pose_z[1] if pose_z else None
            if action in ("walk","run"):
                # W/S/A/D はカメラ相対。入力直前のカメラで目的方向を固定する。
                angle = math.radians(g.cam["yaw"]+{"W":0,"S":180,"A":90,"D":-90}[KEYS[row.get("direction","forward")]])
                self.axis = (-math.sin(angle),math.cos(angle))
        # 同じ方向を割り当てた矢印キーやマウスの旋回も検査の入力に混ぜない。
        for key in (*b"WASD",16,17,37,38,39,40):
            i.down[key] = 0
        i.left = i.hit[32] = 0
        if action in ("walk","run"):
            i.down[ord(KEYS[row.get("direction","forward")])] = 1
            i.down[16] = int(action=="run")
        elif action=="jump" and k==row["start"]:
            i.hit[32] = 1
            row["jump_inputs"].append(k)
        row["inputs"] += 1

    def _observe(self,row,k,g,pose_z,active):
        row["samples"] += 1
        if active and not self.active:
            row["jump_starts"].append(k)
        row["speed_mps"] = round(float(g.speed),5)
        if row["action"] in ("walk","run"):
            x,y = g.pos-self.origin
            row["advance_m"] = round(float(x*self.axis[0]+y*self.axis[1]),5)
            if row["lag_frames"] is None and (abs(row["advance_m"])>.005
                    or getattr(g.sole_fit.work,"plan",None) or g.speed>.05):
                row["lag_frames"] = k-row["start"]
        elif row["action"]=="jump" and pose_z:
            foot,hip = pose_z
            if self.base is None:
                self.base = hip
            # 腰の高さだけでは、歩行の上下動や坂を跳躍と誤認する。
            gap = foot-float(g.st.height(*g.pos))
            if active:
                row["lift_m"] = max(row.get("lift_m",0.),round(hip-self.base,5))
                if gap>.05:
                    row.setdefault("takeoff",k)
            elif "takeoff" in row and abs(gap)<=.03 and not (g.rider and g.rider.airborne):
                row.setdefault("land",k)
                row.setdefault("landing_gap_m",round(gap,5))


def issues(controls,stats):
    """計画と実測を区間単位で照合。一度動いただけでは後続操作を合格にしない。"""
    from ..play import WALK,RUN
    rows = stats["play"].get("controls",[])
    if not stats["play"]["all_finite"] or len(rows)!=len(controls):
        return ["操作区間の実測が不足、または位置や速さが不正です"]
    errors = []
    start = 0
    for n,(item,row) in enumerate(zip(controls,rows),1):
        size = round(item["seconds"]*FPS)
        stop = start+size
        action = item["action"]
        if (row["action"]!=action or row.get("direction")!=item.get("direction") or row["seconds"]!=item["seconds"]
                or (row["start"],row["stop"],row["inputs"],row["samples"])!=(start,stop,size,size)):
            errors.append(f"操作{n}の順序・方向・入力数・観測数が計画と一致しません")
        elif action=="jump":
            if not (row["jump_inputs"]==[start] and row["jump_starts"]==[start+1]
                    and start<row.get("takeoff",0)<row.get("land",0)<=stop
                    and abs(row.get("landing_gap_m",1))<=.03 and .05<row.get("lift_m",0)<math.inf):
                errors.append(f"操作{n}で1回のジャンプ入力・離地・腰の上昇・着地を確認できません")
        elif row["jump_inputs"] or row["jump_starts"]:
            errors.append(f"操作{n}で予定外の跳躍が発生しました")
        elif action=="wait":
            if not 0<=row["speed_mps"]<=max(.06,RUN*math.exp(-9*item["seconds"])+.01):
                errors.append(f"操作{n}で停止への減速を確認できません")
        elif not (1<=(row["lag_frames"] or 0)<=5 and row["advance_m"]>.005 and row["speed_mps"]>.05 and
                  ((row["speed_mps"]>(RUN+WALK)/2)==(action=="run"))):
            errors.append(f"操作{n}の移動方向・速度または入力応答が基準外です")
        start = stop
    return errors
