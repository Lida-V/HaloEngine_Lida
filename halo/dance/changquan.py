# Copyright (c) 2026 Lida
"""長拳（ちょうけん）の動きと、太極拳から長拳へ続く演武の型。書き方は form.py と taiji.py。

遠くまで伸ばす突きと蹴り、低い立ち方、跳躍が特徴の中国拳法。「速く動いて、ぴたりと止まる」を quick（場面の時計の速さ）で書く。
立ち方（弓歩・馬歩・仆歩・虚歩・提膝）と技（冲拳・弾腿・騰空飛脚・旋風脚）は、名前と形が広く知られている物だけを使う。
並べ方・秒数・手の通り道は、このエンジンで決めた創作で、競技の規定の型ではない。"""
from .taiji import PRESS,PUSH,REST,SIT,Side,brush,mirrored as R,part,whip_end

WAIST = ((.03,.36,"waist"),"f","u","fist")          # 腰に引いた拳（左手の値）
PUNCH = ((.88,.66,"shoulder-.04"),"ffffllu","d","fist")         # 半身で、進む向きへ突き切った拳（肩を入れて遠くへ届かせる）
CROSS = ((.88,.66,"shoulder-.04"),"ffffllu","d","fist")
SIDE = ((.12,1.24,"shoulder-.04"),"lllllu","d","fist")   # 横へ突き切った拳
CROWN = ((.16,.40,"crown+.30"),"rru","fu")          # 頭の上へかかげた掌
GUARD = ((.52,.10,"chin"),"uuf","r")                # 顔の前の掌
WING = ((-.12,.86,"shoulder+.10"),"llu","lfd")      # 横へ開いた掌
BOW,HORSE = .28,.44


def turn_back(f,s,D):
    """後ろ（D の方角）へ向き直り、O の足に乗る。A が前へ出る足"""
    m = Side(f,s,D)
    m(.62,("turn","o",46,"heel"),face=100,w=.25,low=.16,quick=1.9,A=R(GUARD),O=((.05,.39,"waist"),"f","u","fist"),look=60)
    m(.56,("turn","a",-4,"ball"),("turn","o",40,"ball"),face=30,w=0.,low=.14,quick=2.2,A=WAIST,O=((.40,.24,"chest"),"f","d","fist"),look=0)


def snap(f,s,D):
    """弾腿冲拳：A のひざを上げ、つま先で前へ蹴り、同時に O の拳で突く"""
    m = Side(f,s,D)
    m(.28,("air","a",0,.38,.10,.40,0,34.),face=14,w=0.,low=.10,quick=3.4,A=WAIST,O=WAIST_O,look=0)
    m(.24,("air","a",0,1.02,.06,.95,0,26.),face=-14,w=0.,low=.09,lean=-5.,quick=5.,A=WAIST,O=PUNCH_O,look=0)
    m(.24,face=-14,w=0.,quick=1.)


WAIST_O,PUNCH_O = R(WAIST),R(PUNCH)


def bow_punch(f,s,D,far=.78):
    """弓歩冲拳：A の足を踏み込み、A の拳、続けて O の拳で突く"""
    m = Side(f,s,D)
    m(.46,("step","a",0,far,.20,0,"heel"),face=-20,w=0.,low=.25,lean=0.,quick=3.6,A=WAIST,O=R(GUARD),look=0)
    m(.24,("turn","o",-45,"ball"),face=-24,w=.68,low=BOW,lean=5.,quick=5.,A=PUNCH,O=WAIST_O)
    m(.12,quick=1.5,face=-24)
    m(.20,face=22,w=.72,low=BOW,quick=5.,A=WAIST,O=PUNCH_O,look=0)
    m(.30,face=22,quick=1.)


def horse(f,s,D,hold=.55):
    """馬歩架打：深く腰を落とし、A の拳を横へ突き、O の掌を頭の上へ"""
    m = Side(f,s,D)
    m(.42,("turn","a",-84,"heel"),("turn","o",-88,"heel"),face=-60,w=.5,low=.26,lean=0.,quick=3.,A=((.34,.10,"chest"),"r","d","fist"),O=R(((.46,.30,"shoulder"),"uuf","r")),look=-40)
    m(.24,face=-88,w=.5,low=HORSE,quick=4.6,A=SIDE,O=R(CROWN),look=0)
    m(hold,face=-88,w=.5,low=HORSE,quick=1.)


def flying(f,s,D):
    """騰空飛脚：踏み込んで沈み、両足で踏み切る。A のひざを振り上げ、空中で O の足を蹴り上げる"""
    m = Side(f,s,D)
    m(.36,face=-30,w=1.,low=.20,quick=2.6,A=((.40,.30,"chest"),"f","d"),O=R(((.30,.50,"hip+.10"),"f","d")),look=0)
    m(.42,("step","o",0,.52,.14,0,"heel"),face=6,w=1.,low=.16,quick=2.6,A=((.20,.55,"waist"),"fd","d"),O=R(((-.10,.60,"waist"),"fd","d")),look=0)
    m(.42,("step","a",0,.22,.14,0,"toe"),face=2,w=0.,low=.24,quick=2.6,A=((-.05,.60,"waist"),"fd","d"),O=R(((-.05,.60,"waist"),"fd","d")))
    m(.24,face=0,w=.5,low=.40,lean=10.,quick=2.6,A=((-.20,.60,"waist"),"bd","r"),O=R(((-.20,.60,"waist"),"bd","r")))
    m(.24,face=0,w=.5,low=.40,lean=6.,quick=2.6,A=((.40,.30,"chest"),"f","d"),O=R(((.40,.30,"chest"),"f","d")))
    m(.60,("step","a",0,.50,.12,-6,"toe"),("step","o",0,.26,.14,0,"toe"),first="a",
      leap=dict(a=[(.0,.20,.12,.80,34.),(.36,.36,.10,.36,44.),(.62,.34,.10,.40,44.),(1.,.10,.12,.86,20.)],
                o=[(.0,-.10,.10,.86,30.),(.24,.50,.08,.34,44.),(.44,.66,.04,-.80,-20.),(.58,.68,.04,-.74,-16.),(.80,.66,.08,.06,20.),(1.,.30,.12,.86,20.)]),      # ひざを伸ばし、顔の高さまで
      face=0,w=.45,low=.26,lean=12.,quick=2.6,A=((-.05,1.0,"shoulder+.05"),"llu","d"),O=R(((.86,.10,"crown-.02"),"fffu","d")),look=0)
    m(.40,face=0,w=.45,low=.42,lean=10.,quick=2.,A=PRESS,O=R(PRESS),look=0)


def empty(f,s,D,hold=.7):
    """虚歩亮掌：O の足に座り、A の足はつま先だけ。O の掌を頭の上、A の手は後ろの勾手"""
    m = Side(f,s,D)
    m(.40,("step","a",0,.40,.04,0,"tap"),face=-26,w=0.,low=.20,quick=2.8,O=R(((.50,-.10,"shoulder"),"uur","b")),A=((.40,.20,"waist"),"f","u"),look=-20)
    m(.30,face=-34,w=0.,low=.25,quick=4.,O=R(CROWN),A=((-.38,.46,"waist-.05"),"bbd","u","hook"),look=0)
    m(hold,face=-34,w=0.,quick=1.)


def tornado(f,s,D):
    """旋風脚：A の足から弧に踏み込み、両足で踏み切って A の側へ回り、O の足を内へ振り抜く。着地は馬歩で、体は D+90 の方を向く（1回転多く数える）"""
    m = Side(f,s,D)
    m(.38,("step","a",8,.44,.12,36,"toe"),face=-6,w=0.,low=.18,quick=2.8,A=((.30,.50,"chest"),"f","d"),O=R(((.10,.62,"waist"),"f","d")),look=0)
    m(.30,face=20,w=1.,low=.20,quick=2.8,A=((.20,.70,"shoulder"),"lf","d"),O=R(((.40,.30,"waist"),"f","d")),look=30)
    m(.42,("step","o",30,.44,.14,84,"toe"),face=62,w=1.,low=.22,quick=2.8,A=((.10,.80,"chest"),"lf","d"),O=R(((.30,.50,"hip+.1"),"fd","d")),look=80)
    m(.26,face=70,w=.5,low=.42,lean=8.,quick=2.6,A=((.30,.60,"waist"),"fl","d"),O=R(((-.05,.60,"waist"),"fd","d")),look=90)
    m(.26,face=124,w=.5,low=.42,lean=4.,quick=2.6,A=((.20,.80,"shoulder"),"lf","d"),O=R(((.40,.40,"waist"),"f","d")),look=140)
    m(.62,("step","a",90,.10,.0,456,"toe"),("step","o",0,.80,.0,444,"toe"),first="a",
      leap=dict(a=[(.0,.10,.16,.84,30.),(.40,.12,.30,.62,34.),(1.,.02,.34,.84,20.)],
                o=[(.0,.0,.16,.86,30.),(.28,.52,.36,.34,20.),(.50,.74,.18,-.62,-30.),(.64,.72,-.18,-.60,-30.),(.84,.56,.10,.20,20.),(1.,.02,.34,.84,20.)]),     # 外から内へ、顔の前を払う
      face=432,w=.5,low=.34,quick=2.4,A=((.84,.06,"crown-.04"),"fffu","r"),O=R(((.20,.90,"shoulder"),"r","d")),look=440)
    m(.34,face=446,w=.5,low=.46,lean=4.,quick=2.4,A=((.34,.10,"chest"),"r","d","fist"),O=R(((.40,.30,"shoulder"),"uuf","r")),look=440)
    m(.24,face=450,w=.5,low=HORSE,lean=0.,quick=4.6,A=SIDE,O=R(CROWN),look=530)
    m(.75,face=450,w=.5,quick=1.,look=530)


def knee_pose(f,s,D,hold=.8):
    """提膝亮掌：O の足で立ち、A のひざを高く上げる。O の掌を頭の上へ、A の手は横の勾手"""
    m = Side(f,s,D)
    m(.40,face=-10,w=0.,low=.12,quick=2.6,A=((.40,.20,"waist"),"f","u"),O=R(((.44,.0,"shoulder"),"uur","b")),look=0)
    m(.38,("air","a",0,.20,.16,.56,0,46.),face=-16,w=0.,low=.02,quick=3.2,A=((.04,1.08,"shoulder+.04"),"ld","rd","hook"),O=R(CROWN),look=40)
    m(hold,face=-16,w=0.,quick=1.,look=40)


def low_sweep(f,s,D,hold=1.1):
    """仆歩穿掌から弓歩架打：上げた A の足を遠くへ下ろして低く沈み、手を足に沿って通し、前へ立ち上がって突く"""
    m = Side(f,s,D)
    m(.50,("step","a",0,.74,.04,-38,"toe"),face=-62,w=0.,low=.42,lean=10.,quick=2.6,A=((.40,.02,"waist"),"frd","r"),O=((-.05,-.95,"shoulder+.10"),"ru","fd"),look=-20)
    m(.46,face=-50,w=.12,low=.48,lean=16.,quick=2.,A=((.50,.54,"hip+.06"),"lf","f"),O=((-.05,-.95,"shoulder+.12"),"ru","fd"),look=0)
    m(.50,("turn","a",6,"heel"),("turn","o",-45,"heel"),face=-10,w=.72,low=BOW,lean=5.,quick=2.6,A=((.50,.40,"shoulder"),"fu","f"),O=WAIST_O,look=0)
    m(.24,face=24,w=.72,low=BOW,lean=6.,quick=4.6,A=CROWN,O=PUNCH_O,look=0)
    m(hold,face=24,w=.72,quick=1.)


SALUTE = dict(L=((.66,.10,"chin-.26"),"uuur","rrrb"),R=((.60,-.18,"chin-.14"),"llllfu","db","fist"),clasp=1.)      # 抱拳礼。右の拳の面に左の掌を当て、指先はあごの高さ。両腕は丸く


def sky(f):
    """太極拳で静かに始まり、長拳で速く強く舞い、静けさへ戻る演武"""
    f.rate = 1.9
    f.strong = 1.4                      # 鍛えた人の筋力
    f.name("起勢")
    f.begin(dict(L=(0,.085,4),R=(0,-.085,-4)),w=.5,face=0.,low=0.,L=REST,R=R(REST))
    f.p(1.2)
    f.p(1.2,w=0.,low=.03)
    f.p(1.7,[("step","L",0,0.,.40,2,"toe")],w=0.,low=.10)
    f.p(1.2,[("turn","R",-2,"heel")],w=.5,low=.03)
    f.p(1.8,low=.05,L=((.74,.24,"shoulder"),"f","d"),R=R(((.74,.24,"shoulder"),"f","d")))
    f.p(2.0,low=.14,L=((.42,.26,"waist"),"ffu","d"),R=R(((.42,.26,"waist"),"ffu","d")))
    f.name("野馬分鬃")
    part(f,1,90,first=True)
    part(f,-1,90)
    f.name("摟膝拗歩")
    brush(f,1,90,first=True)
    f.p(1.,quick=.6)
    f.rate = 1.
    f.name("転身弾腿")
    turn_back(f,-1,-90)
    snap(f,-1,-90)
    f.name("弓歩連環冲拳")
    bow_punch(f,-1,-90)
    f.name("馬歩架打")
    horse(f,-1,-90,.7)
    f.name("騰空飛脚")
    flying(f,1,-90)
    f.name("虚歩亮掌")
    empty(f,1,-90)
    f.name("旋風脚")
    tornado(f,1,-90)
    f.name("進歩連環拳")
    Side(f,1,360)(.44,("turn","o",-40,"ball"),face=0,w=0.,low=.24,quick=3.,A=((.40,.24,"chest"),"f","d","fist"),O=WAIST_O,look=0)
    bow_punch(f,1,360,.74)
    Side(f,-1,360)(.54,face=0,w=0.,low=.26,quick=3.,A=((.40,.24,"chest"),"f","d","fist"),O=WAIST_O,look=0)
    bow_punch(f,-1,360,.72)
    f.name("提膝亮掌")
    knee_pose(f,1,360)
    f.name("仆歩架打")
    low_sweep(f,1,360+60)
    f.rate = 1.7
    f.name("収勢")
    f.p(1.8,[("turn","L",362,"heel")],w=.12,face=372,look=366,low=.14,lean=0.,L=((.40,.62,"shoulder"),"uuf","lf"),R=((.40,-.66,"shoulder"),"uuf","rf"))
    f.p(1.2,w=1.,face=362,look=360,low=.12,L=((.40,.46,"hip+.14"),"fr","ur"),R=((.40,-.46,"hip+.14"),"fl","ul"))
    f.p(2.0,[("step","R",360,0.,.17,356,"toe")],w=1.,face=360,low=.04,L=((.56,.24,"shoulder-.03"),"f","d"),R=R(((.56,.24,"shoulder-.03"),"f","d")))
    f.p(2.2,w=.5,low=0.,L=((.18,.34,"hip+.10"),"f","d"),R=R(((.18,.34,"hip+.10"),"f","d")))
    f.name("抱拳礼")
    f.p(1.7,nod=2.,**SALUTE)
    f.p(1.4,lean=9.,nod=10.,**SALUTE)
    f.p(1.2,lean=9.,nod=10.)
    f.p(1.5,lean=0.,nod=0.)
    f.p(2.)


FORMS = {"天翼演武":sky}
