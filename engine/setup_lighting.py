"""照明の制作ツールを work/lighting だけに入れる。"""
from pathlib import Path
from urllib.request import urlopen
from hashlib import sha256
import json, subprocess, sys

root = Path(__file__).resolve().parents[1] / 'work/lighting'
files = {}
def get(dest, url, digest=None):
    path = root/dest
    data = path.read_bytes() if path.exists() else urlopen(url, timeout=45).read()
    checksum = sha256(data).hexdigest()
    if digest and checksum != digest:
        raise ValueError(f"{dest} 配布元と不一致")
    path.parent.mkdir(exist_ok=True, parents=True)
    if not path.exists():
        path.write_bytes(data)
    files[dest] = dict(url=url, sha256=checksum)

def compile_ao():
    folder=root/"XeGTAO"
    original=(folder/"XeGTAO.hlsli").read_text("utf8")
    # DX11ではエンジンの深度とぼかしを使い、未使用のSM6向け深度生成は含めない。
    head,sep,_=original.partition("// weighted average depth filter")
    if not sep: raise ValueError("XeGTAOの版を確認してください")
    (folder/"MainPass.hlsli").write_text(head,"utf8")
    versions=Path("C:/Program Files (x86)/Windows Kits/10/bin")
    fxc=max(versions.glob("*/x64/fxc.exe"),key=lambda p:tuple(map(int,p.parents[1].name.split("."))))
    subprocess.run([str(fxc),"/nologo","/I",str(folder),"/O3","/T","cs_5_0","/E","CSAO",
                    "/Fo",str(folder/"ao.cso"),str(Path(__file__).with_name("lighting_ao.hlsl"))],check=True)

def setup():
    for name, digest in [
        ('texassemble.exe','b9ae780f38f427604ef71717a7d4468e37ac9ca1cb50514caa9d367f9b4a8fac'),
        ('texconv.exe','0b45ededa2cd2ef99e90bdbbc4c201ed96e1cf6497ce188c8a6aedca91f7fa3c')]:
        get(name, 'https://github.com/microsoft/DirectXTex/releases/download/dec2026/'+name, digest)
    get('DirectXTex/LICENSE','https://raw.githubusercontent.com/microsoft/DirectXTex/dec2026/LICENSE')
    for repo, commit, names in [
        ('selfshadow/ltc_code','31e5e96b54f98f33098f8503003119ba2231a1c6',
         ['LICENSE','fit/results/ltc.js','webgl/shaders/ltc/ltc_quad.fs']),
        ('GameTechDev/XeGTAO','a5b1686c7ea37788eeb3576b5be47f7c03db532c',
         ['LICENSE','Source/Rendering/Shaders/XeGTAO.h','Source/Rendering/Shaders/XeGTAO.hlsli'])]:
        for name in names:
            get(repo.split('/')[1]+'/'+name.split('/')[-1],f'https://raw.githubusercontent.com/{repo}/{commit}/{name}')
    compile_ao()
    (root/'sources.json').write_text(json.dumps(files,indent=2),'utf8')
    if not (root/'python/openexr-3.5.5.dist-info').exists() or not (root/'python/opencolorio-2.6.0.dist-info').exists():
        subprocess.run([sys.executable,'-m','pip','install','--target',str(root/'python'),'--only-binary=:all:',
                        '--no-deps','OpenEXR==3.5.5','opencolorio==2.6.0'], check=True)

if __name__=='__main__':
    setup()
