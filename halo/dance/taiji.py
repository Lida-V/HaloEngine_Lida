# Copyright (c) 2026 Lida
"""簡化24式太極拳の型。順番・足の運び・向き・手の高さは、公開されている分解動作の説明を読み比べて合わせた：
Wikipedia の 24式太極拳（日・英・中）、blog.sina.com.cn/s/blog_67e59bdb0101ixjt.html、shaoerwushu.org/article/1833.html、www.sohu.com/a/570495630_121124693。
説明に数字の無い所（秒数、途中の手の通り道、腰の高さ）は、このファイルで決めた値。

方角は、始めに向いた方（南）を 0 とし、左回りを正とする。東 90、北 180、西 270（または -90）。
Side は「前に出る側」を A、反対の側を O として書く道具。s=-1 で左右が反対になる。"""
from .form import mirrored

BOW = .17       # 弓歩の腰の低さ（脚の長さに対する比）
SIT = .19       # 後ろへ座った時


class Side:
    """s: 1 なら左が前（A＝左）。D: 進む方角。角度・手はすべて、左が前の時の値で書く"""
    def __init__(o,f,s,D):
        o.f,o.s,o.D = f,s,D
        o.a,o.o = ("L","R") if s>0 else ("R","L")

    def __call__(o,sec,*feet,leap=None,w=None,face=None,A=None,O=None,look=None,**k):
        q = dict(k)
        if w is not None:
            q["w"] = w if o.s>0 else 1-w
        if face is not None:
            q["face"] = o.D+o.s*face
            q.setdefault("look",None)
        if look is not None:
            q["look"] = o.D+o.s*look
        if "side" in q:
            q["side"] *= o.s
        for n,h in (("a",A),("o",O)):
            if h is not None:
                q[getattr(o,n)] = h if o.s>0 else mirrored(h)
        out = []
        for c in feet:
            kind,who,*r = c
            who = getattr(o,who)
            if kind=="step":
                r = [o.D+o.s*r[0],r[1],r[2],o.D+o.s*r[3],r[4]]
            elif kind=="turn":
                r = [o.D+o.s*r[0],r[1]]
            else:
                r = [o.D+o.s*r[0],r[1],r[2],r[3],o.D+o.s*r[4],r[5]]
            out.append((kind,who,*r))
        if leap is not None:
            q["leap"] = {getattr(o,n):v for n,v in leap.items()}
            q["first"] = getattr(o,q.pop("first","a"))
        o.f.p(sec,out,**q)


# よく使う手（左手の値。右手は mirrored で作る）
PRESS = ((.10,.44,"hip+.10"),"f","d")               # 股の横で、手のひらを下へ押さえる
R = mirrored
UP = lambda x=.44,y=.08,z="waist": ((x,y,z),"fr","u")       # 球を抱える下の手（左手）
REST = ((.04,.31,"hip-.16"),"df","r","rest")        # 体の横へ下ろした手
OVER = lambda x=.44,y=.12,z="chest+.10": ((x,y,z),"fr","d")   # 球を抱える上の手（左手）
PUSH = ((.80,.10,"nose-.04"),"uuf","f")             # 前へ押し出した手
PALMS = lambda x,z,p="f",g="uuf",y=.20: ((x,y,z),g,p)


def ball(m,sec,*feet,face,w,**k):
    """O の手が上、A の手が下の、球を抱える形"""
    m(sec,*feet,face=face,w=w,O=R(OVER()),A=UP(),**k)


def part(f,s,D,first=False,last=2.4):
    """野馬分鬃：A の手を斜め前上へ、O の手を股の横へ分ける"""
    m = Side(f,s,D)
    if first:
        ball(m,2.4,("step","a",-90,.10,.16,-60,"tap"),face=-88,w=0.,low=SIT)
    else:
        m(1.7,("turn","o",-48,"heel"),face=-14,w=.93,low=SIT-.02,A=((.45,.36,"waist"),"f","ur"),O=((.62,-.20,"shoulder"),"fu","dl"))
        m(1.0,face=-34,w=0.,low=BOW,A=((.40,.24,"waist-.05"),"fr","ur"),O=((.52,-.10,"shoulder"),"fl","d"))
        ball(m,1.7,("step","a",0,.10,.17,-12,"tap"),face=-46,w=0.,low=SIT-.01)
    m(1.7,("step","a",0,.66,.27,0,"heel"),face=-30,w=0.,low=SIT+.03,A=((.54,.06,"chest-.04"),"fr","u"),O=((.36,-.12,"shoulder-.08"),"fl","d"),look=-5)
    m(last,("turn","o",-45,"heel" if first else "ball"),face=0,w=.70,low=BOW,A=((.72,.20,"eye-.02"),"ffu","ur"),O=R(PRESS))


def brush(f,s,D,first=False):
    """搂膝拗步：A の手でひざの前を払い、O の手を耳の横から前へ押す"""
    m = Side(f,s,D)
    if first:
        m(1.5,face=6,w=0.,low=.10,O=((.52,-.04,"waist+.05"),"fl","u"),A=((.34,.36,"chest-.1"),"fu","r"))
        m(2.2,("step","a",0,.08,.16,-20,"tap"),face=-46,w=0.,low=SIT,O=((-.12,-.76,"shoulder+.10"),"rru","u"),A=((.42,-.14,"shoulder-.03"),"fr","d"),look=-62)
    else:
        m(1.7,("turn","o",-48,"heel"),face=-14,w=.93,low=SIT-.02,A=((.34,.42,"waist"),"f","ur"),O=((.60,-.10,"shoulder"),"fu","dl"))
        m(1.0,face=-32,w=0.,low=BOW,A=((.36,.20,"waist-.02"),"fr","u"),O=((.20,-.58,"waist+.1"),"fr","u"))
        m(2.0,("step","a",0,.10,.17,-12,"tap"),face=-52,w=0.,low=SIT,O=((-.12,-.76,"shoulder+.10"),"rru","u"),A=((.42,-.14,"shoulder-.03"),"fr","d"),look=-62)
    m(1.8,("step","a",0,.66,.28,0,"heel"),face=-26,w=0.,low=SIT+.04,O=((.20,-.44,"nose-.06"),"uuf","lf"),A=((.42,-.02,"waist"),"fr","d"),look=0)
    m(2.5,("turn","o",-45,"ball"),face=2,w=.70,low=BOW,O=R(PUSH),A=PRESS)


def repulse(f,s,D):
    """倒巻肱：O の手を耳の横から前へ押しながら、A の足を後ろへ引く。始めは O の足に… ではなく、前の足 A に体重がない姿勢から"""
    m = Side(f,s,D)
    m(2.0,face=-44,O=((-.16,-.74,"shoulder+.12"),"rru","u"),A=((.72,.06,"shoulder+.02"),"f","u"),look=-60,low=.10)
    m(1.7,("step","a",0,-.54,.20,38,"toe"),face=-20,w=0.,low=.12,O=((.20,-.43,"nose-.06"),"uuf","lf"),A=((.60,.14,"chest+.05"),"f","u"),look=0)
    m(1.9,("turn","o",0,"ball"),face=8,w=1.,low=SIT,O=((.78,-.08,"nose-.05"),"uuf","f"),A=((.10,.38,"waist"),"f","u"))


def tail(f,s,D,first):
    """攬雀尾：掤・捋・挤・按"""
    m = Side(f,s,D)
    if first:
        m(1.2,face=-30,w=0.,low=.10,O=((.20,-.72,"shoulder"),"r","u"),A=((.60,.04,"shoulder"),"fr","d"))
        ball(m,1.9,("step","a",0,.08,.16,-20,"tap"),face=-46,w=0.,low=SIT)
    else:
        m(1.4,face=-78,w=0.,low=SIT-.01,A=((.40,.30,"waist"),"fr","u"),O=((.50,-.24,"shoulder"),"fl","d"))
        ball(m,1.6,("step","a",0,.06,.16,-30,"tap"),face=-54,w=0.,low=SIT)
    m(1.6,("step","a",0,.67,.15,0,"heel"),face=-26,w=0.,low=SIT+.04,A=((.50,.03,"chest"),"r","bu"),O=((.32,-.18,"chest"),"fl","d"),look=0)
    m(2.3,("turn","o",-45,"ball"),face=0,w=.70,low=BOW,A=((.58,.06,"shoulder-.04"),"rrf","b"),O=R(PRESS))                                   # 掤
    m(1.4,face=10,w=.66,low=BOW,A=((.74,.16,"shoulder"),"ffu","d"),O=((.58,-.02,"chest+.05"),"f","u"))                               # 捋の迎え
    m(2.2,face=-40,w=.10,low=SIT+.04,A=((.50,.0,"waist+.12"),"fr","dr"),O=((.26,-.30,"waist"),"fr","u"),look=-30)                       # 捋
    m(1.6,face=-46,w=.10,low=SIT,O=((-.06,-.70,"shoulder+.02"),"rru","u"),A=((.46,-.08,"chest+.05"),"r","b"),look=-52)
    m(1.5,face=-14,w=.10,low=SIT,O=((.36,-.12,"chest+.12"),"uuf","f"),A=((.52,.04,"chest+.14"),"r","b"),look=0)
    m(1.8,face=0,w=.70,low=BOW,O=((.56,-.08,"shoulder-.05"),"uuf","f"),A=((.72,.06,"shoulder-.03"),"r","b"))                           # 挤
    m(1.2,face=0,w=.68,low=BOW,A=PALMS(.74,"shoulder","d","f"),O=R(PALMS(.74,"shoulder","d","f")))
    m(2.2,face=0,w=.10,low=SIT+.03,A=PALMS(.36,"chest","fd","fu"),O=R(PALMS(.36,"chest","fd","fu")))
    m(.9,face=0,w=.10,low=SIT+.04,A=PALMS(.34,"waist+.05","fd","fu"),O=R(PALMS(.34,"waist+.05","fd","fu")))
    m(2.1,face=0,w=.70,low=BOW,A=PALMS(.76,"shoulder-.02"),O=R(PALMS(.76,"shoulder-.02")))                                       # 按


HOOK = ((.08,-1.06,"shoulder+.03"),"rd","ld","hook")      # 右手の勾手（体は進む方へ向いた時）
CLOUD_U = ((.52,.46,"nose-.03"),"uuf","l")                  # 雲手：上を通って外へ着いた左手
CLOUD_D = ((.38,-.24,"shoulder-.05"),"rru","b")             # 雲手：下を通って右肩の前へ着いた左手
CLOUD_M = ((.50,.02,"nose-.02"),"uur","b")                   # 顔の前を通る左手
CLOUD_L = ((.42,.0,"waist-.02"),"rrf","bu")                  # 腹の前を通る左手


def whip_end(f):
    """単鞭の後半：左足を東へ出し、左手を顔の前から返して押す"""
    f.p(1.7,[("step","L",90,.67,.16,90,"heel")],w=0.,face=26,look=38,low=SIT+.04,L=((.46,.12,"nose-.06"),"uur","b"),R=((.50,-.92,"shoulder+.03"),"frrd","bld","hook"))
    f.p(2.6,[("turn","R",42,"heel")],w=.70,face=70,look=92,low=BOW,L=((.76,.22,"nose-.02"),"uuf","f"),R=HOOK)


def cloud(f,to,feet=()):
    """雲手を1回。to: 1 なら左へ、-1 なら右へ。先に腰と手が回り、それから足が動く"""
    s = Side(f,to,0)
    s(1.05,face=0,w=.5,low=.12,A=CLOUD_M,O=R(CLOUD_L))
    s(1.25,face=36,w=1.,low=.11,A=CLOUD_U,O=R(CLOUD_D),look=44)
    if feet:
        s(1.25,*feet,face=38,w=1.,low=.11,A=((.46,.56,"shoulder"),"uuf","lf"),O=((.42,.20,"shoulder-.02"),"uur","b"),look=36)


def kick(f,s,to,arms,stand):
    """蹬脚：A の足を引き寄せ、ひざを上げ、かかとで to の方角へ押し出す。stand: 支える足のつま先の方角"""
    m = Side(f,s,to)
    m(1.7,("step","a",0,.06,.15,10,"tap"),face=20,w=0.,low=.10,A=((.56,.02,"waist"),"fr","bu"),O=((.37,-.03,"waist+.04"),"fl","bu"),look=0)
    m(1.5,("air","a",0,.30,.10,.50,0,20.),face=18,w=0.,low=.10,A=((.56,-.03,"shoulder-.02"),"uur","b"),O=((.43,.02,"shoulder-.05"),"uul","b"),look=0)
    m(1.9,("air","a",0,.84,.08,.84,0,-62.),face=20,w=0.,low=.035,A=((.56,.56,"shoulder+.08"),"uuf","fl"),O=((-.10,-.80,"shoulder+.05"),"uur","r"),look=0,lean=-3.)
    m(.6,face=20,w=0.)
    f.now["lean"] = 0.


def snake(f,s,D):
    """下勢独立：低く沈んで A の手を足に沿って通し、立ち上がって O のひざを上げる。始めは O の足で立ち、A の足は浮いている"""
    m = Side(f,s,D)
    hook = ((.04,-1.05,"shoulder+.04"),"rd","ld","hook")
    m(1.7,("air","a",20,.18,.10,.40,-60,30.),face=-72,w=0.,low=.07,O=((.24,-1.02,"shoulder+.05"),"frrd","bld","hook"),A=((.40,-.20,"shoulder"),"uur","b"),look=-86)
    m(2.3,("step","a",0,.68,.04,-38,"toe"),face=-62,w=0.,low=.40,lean=10.,O=hook,A=((.40,.02,"waist"),"frd","r"),look=-30)
    m(1.5,face=-50,w=.12,low=.44,lean=16.,O=hook,A=((.50,.50,"hip+.06"),"lf","f"),look=0)
    m(2.0,("turn","a",22,"heel"),("turn","o",-42,"heel"),face=-4,w=.74,low=.17,lean=3.,A=((.74,.10,"shoulder-.04"),"ffu","r"),O=((-.44,-.40,"hip+.12"),"bbu","u","hook"),look=0)
    m(1.2,face=0,w=1.,low=.12,lean=0.,A=((.56,.20,"chest"),"f","dr"),O=((.06,-.62,"waist-.05"),"fd","l"),look=0)
    m(1.8,("air","o",0,.34,.14,.47,0,34.),face=4,w=1.,low=.035,A=PRESS,O=((.52,-.16,"nose-.05"),"uuf","l"),look=0)
    m(.6,face=4,w=1.)


def shuttle(f,s,D,first):
    """穿梭：A の手を額の前へかかげ、O の手で斜め前へ押す。D は押す方角"""
    m = Side(f,s,D)
    if first:
        m(1.7,("step","o",20,.40,.20,-26,"heel"),face=-10,w=1.,low=.10,A=((.36,.14,"chest-.08"),"f","dr"),O=((.48,-.14,"shoulder-.05"),"fl","d"))
        m(1.1,face=-28,w=0.,low=SIT-.02)
        ball(m,1.6,("step","a",0,.10,.16,-10,"tap"),face=-40,w=0.,low=SIT)
    else:
        m(1.5,("turn","o",-40,"heel"),face=-30,w=.92,low=SIT-.02,A=((.44,.20,"chest-.05"),"f","dr"),O=((.44,-.20,"shoulder"),"fl","d"))
        m(1.0,face=-42,w=0.,low=SIT-.02)
        ball(m,1.6,("step","a",0,.10,.16,-14,"tap"),face=-52,w=0.,low=SIT)
    m(1.7,("step","a",0,.65,.24,0,"heel"),face=-32,w=0.,low=SIT+.04,A=((.56,.06,"shoulder"),"fru","u"),O=((.22,-.30,"chest"),"fu","fd"),look=0)
    m(2.4,("turn","o",-45,"ball"),face=-4,w=.70,low=BOW,A=((.34,.26,"brow+.22"),"rru","fu"),O=((.74,-.06,"nose-.06"),"uuf","f"),look=0)


def simplified24(f):
    S = lambda s,D: Side(f,s,D)
    f.name("起勢")
    f.begin(dict(L=(0,.085,4),R=(0,-.085,-4)),w=.5,face=0.,low=0.,L=REST,R=R(REST))
    f.p(1.4)
    f.p(1.3,w=0.,low=.03)
    f.p(1.7,[("step","L",0,0.,.40,2,"toe")],w=0.,low=.10)
    f.p(1.2,[("turn","R",-2,"heel")],w=.5,low=.03)
    f.p(1.6,low=.015,L=((.52,.24,"chest"),"f","d"),R=R(((.52,.24,"chest"),"f","d")))
    f.p(1.4,low=.10,L=((.74,.24,"shoulder"),"f","d"),R=R(((.74,.24,"shoulder"),"f","d")))
    f.p(2.6,low=.13,L=((.42,.26,"waist"),"ffu","d"),R=R(((.42,.26,"waist"),"ffu","d")))

    f.name("左右野馬分鬃")
    part(f,1,90,first=True)
    part(f,-1,90)
    part(f,1,90)

    f.name("白鶴亮翅")
    m = S(1,90)
    m(1.5,("step","o",0,-.30,.15,-48,"tap"),face=-8,w=1.,low=.10,O=((.54,-.06,"waist+.04"),"fl","u"),A=((.42,.12,"chest+.14"),"fr","d"))
    m(1.5,face=-30,w=0.,low=.11,O=((.58,-.10,"shoulder"),"uul","b"),A=((.38,.06,"chest-.05"),"fr","d"),look=-20)
    m(2.3,("step","a",0,.36,.06,0,"tap"),face=0,w=0.,low=.09,O=((.40,-.30,"brow+.16"),"uul","bl"),A=PRESS)

    f.name("左右摟膝拗歩")
    brush(f,1,90,first=True)
    brush(f,-1,90)
    brush(f,1,90)

    f.name("手揮琵琶")
    m(1.4,("step","o",0,-.32,.13,-44,"tap"),face=4,w=1.,low=.10,O=((.70,-.10,"nose-.06"),"uuf","fl"),A=((.20,.40,"hip+.16"),"f","d"))
    m(1.4,face=-26,w=0.,low=.12,O=((.50,-.16,"shoulder-.05"),"fu","l"),A=((.46,.32,"chest"),"fu","r"))
    m(2.1,("step","a",0,.42,.05,0,"tapheel"),face=-14,w=0.,low=.12,A=((.72,.06,"nose-.04"),"fu","r"),O=((.44,-.04,"chest+.02"),"fu","l"),look=0)

    f.name("左右倒巻肱")
    repulse(f,1,90)
    repulse(f,-1,90)
    repulse(f,1,90)
    repulse(f,-1,90)

    f.name("左攬雀尾")
    tail(f,1,90,True)

    f.name("右攬雀尾")
    f.p(2.6,[("turn","L",-20,"heel")],w=.10,face=14,low=SIT-.02,look=-20,R=((.30,-.66,"shoulder"),"fru","fr"),L=((.40,.46,"shoulder"),"fu","f"))
    f.p(1.3,w=1.,face=-14,low=SIT-.02,L=((.46,.18,"shoulder-.02"),"fr","d"),R=((.36,-.36,"waist"),"fl","u"))
    tail(f,-1,-90,False)

    f.name("単鞭")
    f.p(2.6,[("turn","R",4,"heel")],w=.94,face=26,look=34,low=SIT-.02,L=((.46,.56,"shoulder"),"uuf","lf"),R=((.42,.12,"waist+.05"),"llf","bu"))
    f.p(1.3,w=.5,face=4,low=SIT-.01,L=((.44,.10,"waist"),"rrf","bu"),R=((.50,-.02,"nose-.05"),"uul","b"))
    f.p(1.4,w=0.,face=-26,look=-46,low=SIT-.02,L=((.42,-.18,"chest"),"rru","b"),R=((.50,-.54,"shoulder+.05"),"uuf","rf"))
    f.p(1.7,[("step","L",0,.06,.16,30,"tap")],w=0.,face=-22,look=-46,low=SIT,L=((.40,-.22,"shoulder-.05"),"uur","b"),R=((.62,-.82,"shoulder+.03"),"frdd","bld","hook"))
    whip_end(f)

    f.name("雲手")
    f.p(2.3,[("turn","L",4,"heel"),("turn","R",0,"heel")],w=.10,face=-20,look=-40,low=.12,L=((.40,-.10,"waist"),"rrf","bu"),R=((.40,-.70,"shoulder+.05"),"uuf","rf"))
    f.p(.9,w=0.,face=-34,look=-46,low=.12,L=CLOUD_D,R=R(CLOUD_U))
    close,wide = ("step","o",0,0.,.17,2,"toe"),("step","o",0,0.,.56,2,"toe")
    cloud(f,1,[close])
    cloud(f,-1,[wide])
    cloud(f,1,[close])
    cloud(f,-1,[wide])
    cloud(f,1,[close])

    f.name("単鞭（2回目）")
    f.p(1.1,w=.5,face=4,low=SIT-.02,L=CLOUD_L,R=R(CLOUD_M))
    f.p(1.4,w=0.,face=-26,look=-46,low=SIT-.01,L=((.42,-.18,"chest"),"rru","b"),R=((.50,-.54,"shoulder+.05"),"uuf","rf"))
    f.p(1.5,[("step","L",0,.06,.17,30,"tap")],w=0.,face=-22,look=-46,low=SIT,L=((.40,-.22,"shoulder-.05"),"uur","b"),R=((.62,-.82,"shoulder+.03"),"frdd","bld","hook"))
    whip_end(f)

    f.name("高探馬")
    m = S(1,90)
    m(1.5,("step","o",0,-.32,.13,-45,"tap"),face=-20,w=1.,low=.10,A=((.72,.20,"shoulder"),"f","ur"),O=((-.02,-.78,"shoulder+.08"),"rru","u"),look=0)
    m(1.5,face=-30,w=0.,low=.11,A=((.66,.14,"shoulder-.02"),"f","u"),O=((.20,-.43,"nose-.06"),"uuf","lf"),look=0)
    m(2.0,("step","a",0,.36,.06,0,"tap"),face=4,w=0.,low=.09,O=((.76,-.06,"nose+.02"),"uuf","f"),A=((.26,.22,"waist+.02"),"fr","u"),look=0)

    f.name("右蹬脚")
    f.p(1.8,[("step","L",112,.52,.20,118,"heel")],w=0.,face=72,look=84,low=.11,L=((.47,.03,"shoulder-.02"),"uur","b"),R=((.62,-.08,"shoulder-.05"),"uuf","l"))
    f.p(1.8,[("turn","R",68,"heel")],w=.72,face=96,look=92,low=.12,L=((.44,.62,"shoulder"),"uuf","lf"),R=((.44,-.62,"shoulder"),"uuf","rf"))
    f.p(1.2,w=1.,face=92,look=80,low=.12,L=((.40,.44,"hip+.14"),"fr","ur"),R=((.40,-.44,"hip+.14"),"fl","ul"))
    kick(f,-1,60,None,118)

    f.name("双峰貫耳")
    m = S(-1,60)
    m(1.5,("air","a",0,.36,.12,.50,0,30.),face=12,w=0.,low=.10,A=PALMS(.52,"shoulder-.04","u","f",.14),O=R(PALMS(.52,"shoulder-.04","u","f",.14)),look=0)
    m(1.7,("step","a",0,.62,.20,0,"heel"),face=8,w=0.,low=.13,A=((.22,.34,"waist"),"f","u","fist"),O=R(((.22,.34,"waist"),"f","u","fist")))
    m(1.2,("turn","o",-45,"ball"),face=2,w=.45,low=BOW,A=((.42,.50,"chest"),"fru","rd","fist"),O=R(((.42,.50,"chest"),"fru","rd","fist")))
    m(1.5,face=0,w=.70,low=BOW,A=((.66,.19,"eye-.04"),"uuffr","fd","fist"),O=R(((.66,.19,"eye-.04"),"uuffr","fd","fist")))

    f.name("転身左蹬脚")
    f.p(2.4,[("turn","R",152,"heel")],w=.94,face=130,look=140,low=SIT,L=((.44,.62,"shoulder+.02"),"uuf","lf"),R=((.44,-.62,"shoulder+.02"),"uuf","rf"))
    f.p(1.4,w=0.,face=164,look=185,low=.12,L=((.40,.44,"hip+.14"),"fr","ur"),R=((.40,-.44,"hip+.14"),"fl","ul"))
    kick(f,1,210,None,152)

    f.name("左下勢独立")
    snake(f,1,270)

    f.name("右下勢独立")
    m = S(-1,270)
    f.p(1.6,[("step","R",270,.18,.20,300,"tap")],w=1.,face=300,look=290,low=.08,L=((.30,.66,"shoulder-.05"),"ffu","dl"),R=((.44,-.06,"shoulder"),"uul","b"))
    f.p(1.6,[("turn","L",328,"ball")],w=1.,face=334,look=344,low=.09,L=((.24,1.02,"shoulder+.05"),"flld","brd","hook"),R=((.40,.20,"shoulder"),"uul","b"))
    snake(f,-1,270)

    f.name("左右穿梭")
    shuttle(f,-1,240,True)
    shuttle(f,1,300,False)

    f.name("海底針")
    m = S(1,270)
    m(1.5,("step","o",10,-.32,.14,-44,"tap"),face=8,w=1.,low=.10,A=((.56,.12,"shoulder"),"fr","d"),O=((.44,-.20,"chest"),"fu","dl"),look=0)
    m(1.6,face=-34,w=0.,low=.10,A=((.52,.02,"chest"),"fr","d"),O=((.18,-.43,"nose-.06"),"uuf","lf"),look=-6)
    m(2.1,("step","a",0,.36,.06,0,"tap"),face=-4,w=0.,low=.17,lean=27.,O=((.50,-.04,"hip+.06"),"dff","l"),A=((.16,.42,"hip+.08"),"f","d"),look=0,nod=8.)

    f.name("閃通臂")
    m(1.4,face=-8,w=0.,low=.11,lean=3.,nod=2.,O=((.54,-.08,"shoulder-.02"),"fu","l"),A=((.36,.08,"shoulder-.08"),"uuf","r"),look=0)
    m(1.6,("step","a",0,.65,.16,0,"heel"),face=-22,w=0.,low=SIT,lean=0.,O=((.46,-.20,"nose"),"uuf","lf"),A=((.42,.06,"shoulder-.05"),"uuf","fr"),look=0)
    m(2.2,("turn","o",-45,"ball"),face=-22,w=.70,low=BOW,A=((.78,.24,"nose-.05"),"uuf","f"),O=((.16,-.36,"brow+.18"),"uul","fu"),look=0)

    f.name("転身搬攔捶")
    f.p(2.5,[("turn","L",166,"heel")],w=.10,face=214,look=186,low=SIT-.01,R=((.44,-.36,"shoulder-.04"),"fl","d"),L=((.36,.30,"brow+.10"),"uur","fr"))
    f.p(1.4,[("turn","R",196,"ball")],w=1.,face=166,look=130,low=SIT-.01,R=((.34,.06,"waist"),"lf","d","fist"),L=((.40,.12,"brow"),"uur","f"))
    f.p(1.9,[("step","R",92,.42,.13,52,"heel")],w=1.,face=116,look=92,low=SIT-.02,R=((.62,-.08,"chest+.03"),"fu","u","fist"),L=((.26,.38,"waist-.05"),"f","d"))
    f.p(1.3,w=0.,face=72,look=88,low=SIT-.02,R=((.30,-.46,"chest-.05"),"f","dl","fist"),L=((.44,.48,"chest+.06"),"fu","r"))
    f.p(1.9,[("step","L",90,.64,.16,90,"heel")],w=0.,face=62,look=90,low=SIT,R=((.02,-.36,"waist"),"f","u","fist"),L=((.68,.18,"shoulder-.06"),"fu","r"))
    f.p(2.0,[("turn","R",45,"ball")],w=.70,face=90,look=90,low=BOW,R=((.78,-.06,"chest+.08"),"f","l","fist"),L=((.46,.04,"chest+.10"),"fu","r"))

    f.name("如封似閉")
    m = S(1,90)
    m(1.5,face=2,w=.68,low=BOW,A=PALMS(.70,"shoulder-.06","u","f",.15),O=R(PALMS(.70,"shoulder-.06","u","f",.15)))
    m(2.2,face=0,w=.10,low=SIT+.03,A=PALMS(.34,"chest","br","uuf"),O=R(PALMS(.34,"chest","br","uuf")))
    m(1.0,face=0,w=.10,low=SIT+.04,A=PALMS(.34,"waist+.06","fd","fu"),O=R(PALMS(.34,"waist+.06","fd","fu")))
    m(2.2,face=0,w=.70,low=BOW,A=PALMS(.76,"shoulder-.02"),O=R(PALMS(.76,"shoulder-.02")))

    f.name("十字手")
    f.p(2.5,[("turn","L",2,"heel")],w=.10,face=8,look=-24,low=.12,L=((.40,.62,"shoulder"),"uuf","lf"),R=((.40,-.66,"shoulder"),"uuf","rf"))
    f.p(1.7,[("turn","R",-6,"heel")],w=1.,face=4,look=0,low=.13,L=((.40,.46,"hip+.14"),"fr","ur"),R=((.40,-.46,"hip+.14"),"fl","ul"))
    f.p(1.7,[("step","R",0,0.,.40,0,"toe")],w=1.,face=0,low=.11,L=((.38,.08,"waist+.05"),"rrf","bu"),R=((.52,-.08,"waist+.05"),"llf","bu"))
    f.p(2.0,w=.5,face=0,low=.10,L=((.42,.03,"shoulder-.06"),"uur","b"),R=((.56,-.03,"shoulder-.08"),"uul","b"))

    f.name("収勢")
    f.p(1.8,low=.10,L=((.58,.24,"shoulder-.03"),"f","d"),R=R(((.58,.24,"shoulder-.03"),"f","d")))
    f.p(2.8,low=.01,L=((.18,.34,"hip+.10"),"f","d"),R=R(((.18,.34,"hip+.10"),"f","d")))
    f.p(1.2,w=0.,low=.10,L=REST,R=R(REST))
    f.p(1.6,[("step","L",0,0.,.17,4,"toe")],w=0.,low=.015)
    f.p(1.2,w=.5,low=0.)
    f.p(1.6)


FORMS = {"太極拳24式":simplified24}
