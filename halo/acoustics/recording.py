"""録音と同じマイク位置で測った応答を使うオフライン補正。"""
from contextlib import contextmanager
import os
from pathlib import Path
import tempfile
import numpy as np
from scipy.fft import rfft,irfft,next_fast_len
from scipy.signal import stft,istft,fftconvolve
from scipy.io import wavfile
from ..sound import SR,read


@contextmanager
def new_file(target):
    """同じドライブに書き終えてから、未使用の名前に限って公開する。"""
    if os.path.lexists(target):
        raise FileExistsError(f"同名のファイルがあります: {target}")
    target.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent,prefix=".halo-audio-") as tmp:
        staged=Path(tmp)/target.name
        yield staged
        # 処理中に同名で先に保存した音も守る。POSIX の rename は既存名を置き換える。
        if os.name=="nt":
            staged.rename(target)
        else:
            target.hardlink_to(staged)


def write_new_wav(target,y):
    with new_file(target) as staged:
        with staged.open("xb") as f: wavfile.write(f,SR,y.astype(np.float32))


def response(path):
    h=read(Path(path)).astype(float)
    if not 0<len(h)<=SR*5 or not np.isfinite(h).all() or not h.any():
        raise ValueError("室内応答は無音を除く5秒以内のWAVを指定してください")
    # 直達より前の無音だけを除く。最も強い反射を直達と決めつけない。
    h=h[np.argmax(abs(h)>=.01*max(abs(h))):]
    return h/np.linalg.norm(h)


def remove_room(x,h):
    # 前後に余白を取り、応答の谷を反転するときの過大な増幅を抑える。
    n=next_fast_len(len(x)+2*len(h),real=True)
    H=rfft(h,n)
    power=abs(H)**2
    inv=H.conj()/(power+.001*power.mean())
    return irfft(rfft(x,n)*inv,n)[:len(x)]


def suppress(x,quiet):
    if len(quiet)<round(.02*SR) or not np.isfinite(quiet).all():
        raise ValueError("打撃を含まない雑音見本を20 ms以上確保してください")
    opts=dict(nperseg=960,noverlap=720)
    noise=stft(quiet,**opts,boundary=None,padded=False)[2]
    floor=(abs(noise)**2).mean(axis=1,keepdims=True)
    z=stft(x,**opts)[2]
    gain=np.sqrt(np.clip(1.-floor/np.maximum(abs(z)**2,1.e-20),.01,1.))
    return istft(z*gain,**opts)[1][:len(x)]


def transfer(wav,source,target,out):
    if not out: raise ValueError("--out に新しいWAV名を指定してください")
    x=read(Path(wav))
    if not len(x) or not np.isfinite(x).all() or not x.any(): raise ValueError("録音を確認してください")
    y=fftconvolve(remove_room(x,response(source)),response(target))
    y*=min(1.,.98/max(1.e-12,abs(y).max()))
    path=Path(out)
    write_new_wav(path,y)
    return dict(wav=str(path),seconds=len(y)/SR)
