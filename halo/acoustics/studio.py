"""Sound Studio。選んだ作品だけを端末内で編集する。"""
import argparse
from datetime import datetime
from hashlib import sha256
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from io import BytesIO
import json
from pathlib import Path
import secrets
import sys
from tempfile import TemporaryDirectory
from threading import Lock
from urllib.parse import urlsplit
import numpy as np
from scipy.io import wavfile
from . import load,BUSES,PRESETS
from .production import automatic
from .recording import new_file
from .scene import group
from .space import Space
from .synth import Synth
from ..i18n import get_lang as _get_lang, t as _t
from ..sound import Bank,SR


def preview(folder,cfg,start):
    """固定した耳で最大12秒。動画のカメラ・背景の計算は本番に任せる。"""
    synth=Synth(cfg,folder,Bank(folder) if any(group(e)=="game" for e in cfg["events"]) else None,live=True)
    space=Space(cfg)
    listener=(np.array([0.,-2.,1.5]),np.array([1.,0.,0.]),np.zeros(3),np.array([0.,1.,0.]))
    mix=cfg["mix"]
    out=np.zeros((12*SR,2),np.float32)
    end=0
    for event in cfg["events"]:
        offset=round((event["t"]-start)*SR)
        if offset<0 or offset>=len(out): continue
        dry=synth.render(event)[:len(out)-offset]
        y=space.direct(dry,event,listener)[:len(out)-offset]
        out[offset:offset+len(y)]+=y*mix.get(group(event),1.)
        end=max(end,offset+len(y))
    if not end: raise ValueError("再生位置から12秒以内に予約音がありません")
    if "hearing" in cfg:
        from .hearing.offline import listen
        from .hearing import prepare
        y=listen(cfg,[e for e in cfg["events"] if 0<=e["t"]-start<12],synth.render,start,end/SR+1.5,(listener[0],listener[1],listener[3]),space,prepare(cfg,folder))
    else: y=space.room(out[:end],tail=True)*mix.get("master",1.)
    data=BytesIO()
    wavfile.write(data,SR,np.rint(np.clip(y,-.98,.98)*32767).astype(np.int16))
    return data.getvalue()


def listening(value):
    """立体音響の欄に出す選択肢と、短い指示を項目に直した今の設定。"""
    from .hearing.presets import TARGETS,TONES,places,words
    return dict(places=[v[0] for v in places().values()],tones=TONES,targets=list(TARGETS),
                now=words(value) if isinstance(value,str) else value)


def serve(folder,video=None):
    from ..portable import _output_state
    folder=Path(folder).resolve()
    if video:
        video=Path(video).resolve(strict=True)
        if not video.is_file() or video.suffix.lower() not in (".mp4",".webm") or video.stat().st_size>128*1024**2:
            raise ValueError("同期確認用の映像は128 MiB以内のMP4またはWebMを指定してください")
    project=folder/"project.json"
    spec=json.loads(project.read_text("utf-8-sig"))
    file=folder/"sound.json"
    conflict="別の編集があります。このタブの変更は未保存です。別のタブで最新版を確認してください"
    def current():
        state=_output_state(file)
        if state is None: return None,None
        if file.samefile(project): raise ValueError("音の設計が場面ファイルと重なっています")
        data=file.read_bytes()
        if _output_state(file)!=state: raise ValueError(conflict)
        return state,data
    def revision(data):
        return "missing" if data is None else sha256(data).hexdigest()
    current()
    token=secrets.token_hex(16)
    lock=Lock()
    template=Path(__file__).with_name("studio.html").read_text("utf8")
    initial=automatic(spec)
    def page():
        _,original=current()
        config=json.loads(original.decode("utf-8-sig")) if original is not None else initial
        if not isinstance(config,dict): raise ValueError("sound.json の設計を確認してください")
        clips=[p.stem for p in (folder/"sounds/cues").glob("*.wav") if p.is_file()]
        state=dict(project=folder.name,design=config,suggest=initial,buses=BUSES,film=bool(video),
                   hearing=listening(config.get("hearing")),presets=list(PRESETS),available=clips,token=token,exists=original is not None,
                   revision=revision(original),lang=_get_lang())
        return template.replace("@STATE@",json.dumps(state,ensure_ascii=False).replace("<","\\u003c")).encode()

    def save(design,expected):
        state,original=current()
        if expected!=revision(original): raise ValueError(conflict)
        new=(json.dumps(design,ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode()
        if original is None:
            with new_file(file) as staged: staged.write_bytes(new)
        elif new!=original:
            history=folder/"audio"/"history"
            for parent in (history.parent,history):
                if parent.is_symlink() or (hasattr(parent,"is_junction") and parent.is_junction()):
                    raise ValueError("音の履歴にリンクは使えません")
            with TemporaryDirectory(dir=folder,prefix=".halo-studio-") as tmp:
                staged=Path(tmp)/file.name
                staged.write_bytes(new)
                stamp=datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                with new_file(history/(stamp+".json")) as backup: backup.write_bytes(original)
                # 履歴を書いている間に別のソフトが編集・削除した場合も取り消さない。
                if current()!=(state,original): raise ValueError(conflict)
                staged.replace(file)
        return revision(new)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args): pass
        def allowed(self):
            return self.headers.get("Host")==f"127.0.0.1:{self.server.server_port}"
        def reply(self,mime,data,status=200):
            self.send_response(status)
            self.send_header("Content-Type",mime)
            self.send_header("Content-Length",str(len(data)))
            self.send_header("Cache-Control","no-store")
            self.send_header("Cross-Origin-Resource-Policy","same-origin")
            self.send_header("Content-Security-Policy","default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; media-src blob:; connect-src 'self'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(data)
        def do_GET(self):
            parsed = urlsplit(self.path)
            if not self.allowed() or parsed.path != "/": return self.send_error(404)
            try:
                with lock: data=page()
            except (ValueError,OSError,RecursionError) as e:
                return self.reply("text/plain; charset=utf-8",str(e).encode(),400)
            self.reply("text/html; charset=utf-8",data)
        def do_POST(self):
            if (not self.allowed() or self.headers.get("Origin")!="http://"+self.headers["Host"]
                    or self.headers.get("X-Halo")!=token or self.path not in ("/save","/listen","/film","/space")):
                return self.send_error(403)
            if self.path=="/film":
                if not video: return self.send_error(404)
                return self.reply("video/"+video.suffix[1:].lower(),video.read_bytes())
            with lock:
                try:
                    n=int(self.headers.get("Content-Length",0))
                    if not 0<n<=4000000: raise ValueError("設計は4 MB以内")
                    row=json.loads(self.rfile.read(n))
                    design=row["design"]
                    if not isinstance(design,dict): raise ValueError("音の設計を指定してください")
                    cfg=load(folder,design=design)
                    if self.path=="/space":
                        from .hearing.__main__ import simulate
                        r=simulate(folder,cfg.get("hearing"))
                        return self.reply("text/plain; charset=utf-8",f"{len(r['places'])} か所の響きを計算しました".encode())
                    if self.path=="/listen":
                        return self.reply("audio/wav",preview(folder,cfg,float(row.get("start",0))))
                    saved=save(design,row.get("revision"))
                    self.reply("application/json",json.dumps(dict(revision=saved)).encode())
                except (ValueError,TypeError,KeyError,AttributeError,RuntimeError,OSError,RecursionError) as e:
                    self.reply("text/plain; charset=utf-8",str(e).encode(),400)
    return ThreadingHTTPServer(("127.0.0.1",0),Handler)


if __name__=="__main__":
    from halo import license as _license
    _license.notify_startup(sys.argv[1:])
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("project",type=Path)
    p.add_argument("--open",action="store_true")
    p.add_argument("--video",type=Path,help=_t("同期確認に使うMP4またはWebM","MP4 or WebM video for sync preview","用于同步预览的 MP4 或 WebM 视频"))
    args=p.parse_args()
    with serve(args.project,args.video) as server:
        lang = _get_lang()
        url=f"http://127.0.0.1:{server.server_port}/?lang={lang}"
        print(url,flush=True)
        if args.open:
            import webbrowser
            webbrowser.open(url)
        try: server.serve_forever()
        except KeyboardInterrupt: pass
