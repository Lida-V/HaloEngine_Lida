"""制作指示をPC内のLocalLLMへ渡し、応答を未検査の候補として返す。"""
import http.client
import json
import math
import os
import socket
from threading import Timer
import time
from urllib.parse import urlsplit

from . import _unique


# critique と同じ既設のモデル。テキストだけの計画に画像処理の依存を持ち込まない。
MODEL = "qwen3.8-27b-local"
DEFAULT_URL = "http://127.0.0.1:18080"
_LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")
_PROMPT = 128 * 1024
_CONTENT = 16 * 1024
_RESPONSE = 64 * 1024


def _size(text,limit):
    if type(text) is not str or not text.strip() or len(text)>limit or len(text.encode("utf8"))>limit:
        raise ValueError("対話AIに渡す文または応答の形式・長さを確認してください")


def _check(value,depth=0):
    if depth>32:
        raise ValueError("JSONの入れ子が深すぎます")
    if isinstance(value,dict):
        for key,item in value.items():
            key.encode("utf8")
            _check(item,depth+1)
    elif isinstance(value,list):
        for item in value:
            _check(item,depth+1)
    elif isinstance(value,str):
        value.encode("utf8")
    elif isinstance(value,float) and not math.isfinite(value):
        raise ValueError("有限の数値が必要です")


def _object(text):
    try:
        data = json.loads(text,object_pairs_hook=_unique)
        # 1e999 の桁あふれ、NaN と Infinity、単独のサロゲートも許さない。
        _check(data)
    except (ValueError,RecursionError):
        raise ValueError("対話AIのJSONが不正です。重複や途中で切れた指定を確認してください") from None
    if type(data) is not dict:
        raise ValueError("対話AIの応答にはJSONオブジェクトを1件だけ指定してください")
    return data


def decode(text: str) -> dict:
    """説明やコードフェンスを削らず、応答全体が単一のJSONオブジェクトか調べる。"""
    _size(text,_CONTENT)
    return _object(text)


def _message(response):
    if response.status!=200:
        raise ValueError(f"PC内の対話AIが応答できません HTTP {response.status}")
    raw = response.read(_RESPONSE+1)
    size = response.getheader("Content-Length")
    if len(raw)>_RESPONSE or (size is not None and size.strip()!=str(len(raw))):
        raise ValueError("対話AIのHTTP応答が長すぎるか、途中で切れました")
    try:
        result = _object(raw.decode("utf8"))
    except UnicodeDecodeError:
        raise ValueError("対話AIの応答がUTF-8ではありません") from None
    choices = result.get("choices")
    if result.get("error") or type(choices) is not list or len(choices)!=1 or type(choices[0]) is not dict:
        raise ValueError("対話AIの候補を1件に確定できません")
    choice = choices[0]
    message = choice.get("message")
    if (choice.get("finish_reason")!="stop" or type(message) is not dict
            or message.get("role")!="assistant" or message.get("refusal")
            or message.get("tool_calls") or message.get("function_call")):
        raise ValueError("対話AIの回答が未完了または指定外の形式です")
    return decode(message.get("content"))


def budget():
    """選択、検査、訂正を合わせた待ち時間。接続ごとに延長しない。"""
    try:
        seconds = int(os.environ.get("HALO_DIALOGUE_TIMEOUT","240"))
        if 1<=seconds<=1800:
            return seconds
    except ValueError:
        pass
    raise ValueError("HALO_DIALOGUE_TIMEOUT は1〜1800の整数秒で指定してください")


def _interrupt(sock):
    # HTTP応答が少量ずつ届く場合にも、全体の制限で読み取りを終了する。
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass


def selected_model():
    """対話AIのモデル名を返す。明示環境変数 > HALO_AUTO_TUNE=1 時のPCプロファイル > 既定 MODEL。"""
    explicit = os.environ.get("HALO_DIALOGUE_MODEL", "").strip()
    if explicit:
        return explicit
    if os.environ.get("HALO_AUTO_TUNE", "").strip().lower() in ("1", "true", "yes"):
        try:
            from ..core import profile
            rec = profile.load(save=False)["tools"]["ai"].get("llm_model")
            if rec:
                return str(rec)
        except Exception:
            pass
    return MODEL


def recommended_threads():
    """推論用スレッド数 (threads, batch_threads) を返す。環境変数優先、無ければPCプロファイル。"""
    def _env_int(name):
        raw = os.environ.get(name, "").strip()
        if not raw:
            return None
        try:
            val = int(raw)
            return val if val > 0 else None
        except ValueError:
            return None

    t, tb = _env_int("LLAMA_ARG_THREADS"), _env_int("LLAMA_ARG_THREADS_BATCH")
    if t is not None and tb is not None:
        return t, tb
    try:
        from ..core import profile
        ai = profile.load(save=False)["tools"]["ai"]
        return (t if t is not None else int(ai["llm_threads"]),
                tb if tb is not None else int(ai["llm_batch_threads"]))
    except Exception:
        return (t if t is not None else 4, tb if tb is not None else 8)


def endpoint(url=None):
    """HALO_LLM_URL を検証して (host, port, path) を返す。PC内ループバック HTTP のみ許可する。"""
    raw = os.environ.get("HALO_LLM_URL", "") if url is None else url
    text = str(raw).strip() or DEFAULT_URL
    parsed = urlsplit(text)
    if parsed.scheme != "http":
        raise ValueError("HALO_LLM_URL は http:// のPC内ループバックアドレスのみ指定できます")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("HALO_LLM_URL に認証情報（ユーザー名・パスワード）を含めることはできません")
    if parsed.query or parsed.fragment:
        raise ValueError("HALO_LLM_URL にクエリ文字列やフラグメントを含めることはできません")
    host = (parsed.hostname or "").lower()
    if host not in _LOOPBACK_HOSTS:
        raise ValueError("HALO_LLM_URL の接続先は 127.0.0.1 / localhost / ::1 のみ許可されます")
    try:
        port = 18080 if parsed.port is None else parsed.port
    except ValueError:
        raise ValueError("HALO_LLM_URL のポート番号が不正です（1〜65535）") from None
    if not (1 <= port <= 65535):
        raise ValueError("HALO_LLM_URL のポート番号は 1〜65535 で指定してください")
    path = parsed.path or ""
    if any(ch.isspace() or ord(ch) < 32 for ch in path) or ".." in path.split("/"):
        raise ValueError("HALO_LLM_URL のパスが不正です")
    if path in ("", "/", "/v1", "/v1/"):
        path = "/v1/chat/completions"
    return host, port, path


def ask(prompt: str,*,deadline=None) -> dict:
    """経路と送信先をPC内ループバックに固定する。モデルの起動、外部接続への切替、操作の実行はしない。"""
    _size(prompt,_PROMPT)
    host, port, path = endpoint()
    payload = dict(model=selected_model(),messages=[dict(role="user",content=prompt)],stream=False,
                   temperature=0,max_tokens=1536,chat_template_kwargs=dict(enable_thinking=False),
                   response_format=dict(type="json_object"))
    if deadline is None:
        deadline = time.monotonic()+budget()
    timeout = "PC内の対話AIが制限時間に達しました。制作は開始していません"
    left = deadline-time.monotonic()
    if left<=0:
        raise TimeoutError(timeout)
    client = http.client.HTTPConnection(host,port,timeout=min(5,left))
    timer = None
    try:
        client.connect()
        left = deadline-time.monotonic()
        if left<=0:
            raise TimeoutError(timeout)
        client.sock.settimeout(left)
        timer = Timer(left,_interrupt,args=(client.sock,))
        timer.daemon = True
        timer.start()
        client.request("POST",path,json.dumps(payload,ensure_ascii=False).encode("utf8"),
                       {"Content-Type":"application/json"})
        with client.getresponse() as response:
            answer = _message(response)
        if time.monotonic()>=deadline:
            raise TimeoutError(timeout)
        return answer
    except TimeoutError as exc:
        reason = timeout if timer else "PC内の対話AIへの接続が時間切れです。制作は開始していません"
        raise TimeoutError(reason) from exc
    except (OSError,http.client.HTTPException,ValueError) as exc:
        if time.monotonic()>=deadline:
            raise TimeoutError(timeout) from exc
        if isinstance(exc,ValueError):
            raise
        raise ValueError("PC内の対話AIに接続できません。LocalLLM の起動と応答を確認してください") from exc
    finally:
        if timer:
            timer.cancel()
        client.close()
