"""歩行の遊手を制作時に解く。角度は度、長さ比は無次元。"""
import numpy as np

from .tools import Z, deg, lag, log, unit


def coupled(extension, lengths, dt):
    """屈筋腱の長さと関節ばねの釣り合い。長さは4指×3節。"""
    # 関節の中立角。小指側は安静時の屈曲を深くする。実測筋力値ではない。
    neutral = np.array([[17., 24., 12.], [21., 30., 15.],
                        [25., 36., 18.], [29., 40., 21.]])
    # 各関節のモーメントアームと柔らかさ。DIP と PIP の伸展機構をばねで連結。
    r = np.sqrt(np.clip(lengths / lengths.mean(0), .45, 1.65)) * [1., .78, .52]
    link = np.array([0., -.62, 1.])
    K = np.diag([1.1, .65, 1.]) + 1.6 * np.outer(link, link)
    # 手首伸展に伴う腱の張力増加を3関節へ分配。逆向きには伸筋が働く。
    response = np.linalg.solve(K + 1.8*r[:,:,None]*r[:,None,:], r[...,None])[...,0]
    target = neutral + np.asarray(extension)[:,None,None] * 2.75 * response
    return np.clip(lag(target, dt, 4.8, .82), [6, 8, 3], [48, 65, 40])


def walk(rig, G, dt):
    """既存の脱力姿勢のうち、指骨がそろう側を置換。握りや接触の指定には使わない。"""
    for side, sign in (("L", 1), ("R", -1)):
        names = [[f"{digit}{i}.{side}" for i in (1, 2, 3)]
                 for digit in ("Index", "Middle", "Ring", "Little", "Thumb")]
        if not all(n in rig.i for row in names for n in row):
            continue
        ids = np.array([[rig.i[n] for n in row] for row in names])
        delta = rig.T[ids] - rig.H[ids]
        lengths = np.linalg.norm(delta, axis=2)
        if lengths.min() < 1e-7:
            continue
        h = f"Hand.{side}"
        fore = G[f"Forearm.{side}"]
        # 体幹から見た腕の振りで手首を遅らせる。旋回による角速度は含めない。
        axis = unit(np.cross(delta[1,0], -Z))
        swing = (G["UpperChest"].transpose(0,2,1) @ fore @ unit(delta[1,0]))[:,0]
        drive = np.clip(np.gradient(swing, dt) * 2.6, -7., 7.) if len(swing)>1 else swing*0.
        wrist = G[h] @ deg(axis, lag(drive, dt, 3.5, .78))
        G[h] = wrist
        flex = np.degrees(log(fore.transpose(0,2,1) @ wrist) @ axis)
        q = coupled(np.clip(6.-flex, -18., 20.), lengths[:4], dt)
        for i, row in enumerate(names):
            m = wrist
            for j, n in enumerate(row):
                if i == 4:
                    # 母指の対立は他の指と別軸。掌側への回り込みと指節の屈曲。
                    if j == 0:
                        m = m @ deg(Z, sign * 13.) @ deg(axis, 17.)
                    m = m @ deg(Z, sign * (.35, .53, .45)[j] * q[:,0,0])
                else:
                    m = m @ deg(np.cross(delta[i,j], -Z), q[:,i,j])
                G[n] = m


def transition(guard, mix, D, P):
    """待機と歩行を混ぜる間だけ、張り出した布に指先が入る前に肩を開く。"""
    if not guard or not guard.sides or mix["idle"]<.001 or mix["walk"]<.001:
        return
    # 歩幅が伸びてから布が追い付く。両端を0にし、歩行が約8割のとき最大2.7度。
    angle = np.radians(2.7) * mix["idle"] * mix["walk"]**5 / ((5/6)**5/6)
    c,s = np.cos(angle),np.sin(angle)
    chest = D[guard.chest_i]
    for _,sign,sh,own,_ in guard.sides:
        Q = chest @ np.array([[1.,0.,0.],[0.,c,-sign*s],[0.,sign*s,c]]) @ chest.T
        pivot = P[sh].copy()
        D[own] = Q@D[own]
        P[own] = pivot+(P[own]-pivot)@Q.T
