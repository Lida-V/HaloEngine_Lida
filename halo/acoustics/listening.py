"""無記名の打音比較。参照・候補2音をそろえ、採点と候補の対応表は別にする。"""
from pathlib import Path
from tempfile import TemporaryDirectory
import html
import json
import secrets
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter,sosfilt
from ..sound import read,SR

CRITERIA=("attack","tone","tail","overall")
CHOICES=("A","B","tie","unsure")


def weighted(x):
    # 極低域を抑え、高域を強めた共通のエネルギー尺度。音量感の完全な一致は保証しない。
    y=sosfilt(butter(2,45,btype="highpass",fs=SR,output="sos"),x)
    bright=sosfilt(butter(1,1600,btype="highpass",fs=SR,output="sos"),y)
    return np.linalg.norm(y+.58*bright)


def prepare(clips):
    if len(clips)!=3: raise ValueError("基準と候補2音が必要です")
    takes=[]
    for x in clips:
        x=np.asarray(x,float)
        if x.ndim!=1 or not SR*.02<=len(x)<=SR*3 or not np.isfinite(x).all() or np.max(abs(x))<1.e-8:
            raise ValueError("20 ms〜3秒の無音でない単発音を指定してください")
        start=int(np.argmax(abs(x)>=.12*np.max(abs(x))))
        if len(x)-start<.015*SR: raise ValueError("打撃後の区間が短すぎます")
        # アタック前の2 msを保持し、先頭の時刻と末尾までの長さを共通にする。
        lead=SR//500
        y=np.pad(x[max(0,start-lead):],(max(0,lead-start),0))
        y[:lead]*=np.linspace(0,1,lead)
        y[-SR//200:]*=np.linspace(1,0,SR//200)
        takes.append(y)
    n=max(map(len,takes))+SR//5
    padded=[np.pad(x,(SR//10,n-len(x)-SR//10)) for x in takes]
    rows=np.array([x/weighted(x) for x in padded])
    pcm=np.rint(rows*(.70*32767/np.max(abs(rows)))).astype(np.int16)
    levels=20*np.log10([weighted(x.astype(float)) for x in pcm])
    return pcm,float(np.ptp(levels))


def audition(trials,out,credit=""):
    if not 1<=len(trials)<=32: raise ValueError("試聴は1〜32組")
    if not out: raise ValueError("--out に新規フォルダを指定してください")
    out=Path(out)
    def check_destination():
        if out.is_symlink() or out.exists(): raise ValueError("試聴用に新しい出力先を指定してください")
    check_destination()
    rng=secrets.SystemRandom()
    order=([0,1]*(len(trials)//2))+([rng.randrange(2)] if len(trials)%2 else [])
    rng.shuffle(order)
    key=dict(session=secrets.token_hex(8),order=order,spread_db=[])
    files=[]
    for trial,flip in zip(trials,order):
        clips,spread=prepare(trial)
        files.append(clips[[0,1+flip,2-flip]])
        key["spread_db"].append(spread)
    template=Path(__file__).with_name("listening.html").read_text("utf8")
    page=template.replace("@SESSION@",key["session"]).replace("@N@",str(len(files))).replace("@CREDIT@",html.escape(credit))
    # 回答の対応表と全音源がそろってから、試聴用のフォルダを一度に公開する。
    out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=out.parent,prefix=".halo-listen-") as tmp:
        staged=Path(tmp)/"session"
        staged.mkdir()
        for i,row in enumerate(files,1):
            for label,x in zip(("ref","A","B"),row):
                wavfile.write(staged/f"{i}-{label}.wav",SR,x)
        (staged/"index.html").write_text(page,"utf8")
        (staged/"key.json").write_text(json.dumps(key,indent=2),"utf8")
        check_destination()
        staged.rename(out)
    return dict(page=str(out/"index.html"),trials=len(files),max_spread_db=max(key["spread_db"]))


def from_wavs(groups,out):
    return audition([[read(Path(p)) for p in group] for group in groups],out)


def results(key_file,answers_file):
    key,answers=[json.loads(Path(p).read_text("utf-8-sig")) for p in (key_file,answers_file)]
    return tally(key,answers)


def tally(key,answers):
    if not isinstance(key,dict) or not isinstance(answers,dict) or not key.get("session") or key["session"]!=answers.get("session"):
        raise ValueError("試聴と回答の組が違います")
    order=key.get("order")
    rows=answers.get("ratings")
    if (not isinstance(order,list) or not 1<=len(order)<=32 or not isinstance(rows,list)
            or len(rows)!=len(order) or any(type(i)!=int or i not in (0,1) for i in order)):
        raise ValueError("試聴回数と回答数を確認してください")
    counts={k:dict(first=0,second=0,tie=0,unsure=0) for k in CRITERIA}
    for row,flip in zip(rows,order):
        if not isinstance(row,dict) or set(row)!=set(CRITERIA): raise ValueError("判定項目に不足または余分があります")
        for k,v in row.items():
            if v not in CHOICES: raise ValueError("無効な判定があります")
            label=("first","second")[int(v=="B")^flip] if v in ("A","B") else v
            counts[k][label]+=1
    return dict(trials=len(rows),counts=counts)
