"""試聴フォルダの画面と各組の3音だけをこの端末で配信する。"""
import argparse
import json
import secrets
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from .listening import tally


def prepare(folder):
    folder=Path(folder)
    key=json.loads((folder/"key.json").read_text("utf8"))
    count=len(key["order"])
    if not 1<=count<=32: raise ValueError("試聴は1〜32組")
    # パスは事前に確定し、リクエストの文字列でファイルを開かない。
    def asset(name):
        file=folder/name
        if file.is_symlink() or not file.is_file(): raise ValueError(f"試聴ファイルを確認してください {name}")
        return file.read_bytes()
    page=asset("index.html")
    if key["session"].encode() not in page: raise ValueError("対応表と画面が一致しません")
    files={"/":("text/html; charset=utf-8",page.replace(b"<main>",b"<main data-local>",1))}
    for i in range(1,count+1):
        for label in ("ref","A","B"):
            name=f"{i}-{label}.wav"
            files["/"+name]=("audio/wav",asset(name))

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            host="127.0.0.1:"+str(self.server.server_port)
            if (self.path!="/ratings" or self.headers.get("Host")!=host or
                    self.headers.get("Origin")!="http://"+host or
                    self.headers.get("Content-Type")!="application/json"):
                self.send_error(403)
                return
            try:
                length=int(self.headers.get("Content-Length","0"))
                if not 0<length<=8192: raise ValueError()
                answers=json.loads(self.rfile.read(length).decode("utf8"))
                tally(key,answers)
                if set(answers)!={"session","ratings"}: raise ValueError()
            except (ValueError,RecursionError):
                self.send_error(400)
                return
            name="ratings-"+secrets.token_hex(8)+".json"
            try:
                with (folder/name).open("x",encoding="utf8") as out:
                    json.dump(answers,out,indent=2)
            except OSError:
                self.send_error(500)
                return
            self.send_response(201)
            self.send_header("Content-Type","text/plain")
            self.end_headers()
            self.wfile.write(name.encode())

        def do_GET(self):
            if self.headers.get("Host")!="127.0.0.1:"+str(self.server.server_port):
                self.send_error(403)
                return
            if self.path not in files:
                self.send_error(404)
                return
            mime,data=files[self.path]
            self.send_response(200)
            self.send_header("Content-Type",mime)
            self.send_header("Content-Length",str(len(data)))
            self.send_header("Cache-Control","no-store")
            self.send_header("Cross-Origin-Resource-Policy","same-origin")
            self.send_header("Content-Security-Policy","default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; media-src 'self'; connect-src 'self'; frame-ancestors 'none'")
            self.end_headers()
            if self.command=="GET": self.wfile.write(data)

        do_HEAD=do_GET

        def log_message(self,*args):
            pass

    return ThreadingHTTPServer(("127.0.0.1",0),Handler)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    with prepare(parser.parse_args().folder) as server:
        print(f"http://127.0.0.1:{server.server_port}/",flush=True)
        try: server.serve_forever()
        except KeyboardInterrupt: pass
