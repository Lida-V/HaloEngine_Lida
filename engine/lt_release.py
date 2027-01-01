"""LT29 端末内で展開検査する照明サンプル。ゲーム本体や第三者ライブラリのインストーラは含めない。"""
from pathlib import Path
import ast,hashlib,json,sys,zipfile
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from halo import spec

CORE="""halo/__init__.py halo/spec.py halo/graphics.py halo/core/__init__.py
halo/core/geom.py halo/core/render.py halo/core/coords.py halo/core/ice_geometry.py
halo/core/calc.py halo/core/gpu.py halo/win_shaders.py halo/vfx/__init__.py halo/vfx/skin.py
halo/lighting/__init__.py halo/lighting/advanced.py halo/lighting/gpu.py
halo/lighting/rays.py halo/lighting/diffusion.py
engine/shaders.hlsl engine/wave_surface.hlsl engine/lighting_post.hlsl
engine/moving_bounce.hlsl engine/temporal.hlsl engine/vfx.hlsl bin/halo_core.dll""".split()
OPT="""work/lighting/ltc_code/ltc.js work/lighting/ltc_code/LICENSE
work/lighting/XeGTAO/ao.cso work/lighting/XeGTAO/LICENSE""".split()
OUT=ROOT/'work/LT29/release'

def missing(files):
    """読み込んだだけで要る halo の部品のうち、files（名前→中身）に無い物。関数の中で読む物は tests/eng_lt_release_pack.py core で動かして見る"""
    has=lambda q:'/'.join(q)+'.py' in files or '/'.join(q)+'/__init__.py' in files
    out=set()
    for name,data in files.items():
        if not name.startswith('halo/') or not name.endswith('.py'):continue
        package=name.split('/')[:-1]
        if package!=['halo'] and '/'.join(package)+'/__init__.py' not in files:out.add('.'.join(package))
        for x in ast.parse(data).body:
            if not isinstance(x,(ast.Import,ast.ImportFrom)):continue
            if isinstance(x,ast.Import):targets=[a.name.split('.') for a in x.names]
            else:
                base=(package[:len(package)-x.level+1] if x.level else [])+(x.module.split('.') if x.module else [])
                init=files.get('/'.join(base)+'/__init__.py',b'').decode()
                targets=[base]+[base+[a.name] for a in x.names if (ROOT/'/'.join(base)/(a.name+'.py')).is_file() and a.name+'=' not in init.replace(' ','')]
            out|={'.'.join(q) for q in targets if q[0]=='halo' and not has(q)}
    return sorted(out)

def pack(folder=OUT):
    folder.mkdir(parents=True,exist_ok=True)
    st=spec.normalize({})
    common={name:(ROOT/name).read_bytes() for name in CORE}
    if missing(common):raise RuntimeError('配布に足りない部品 '+' '.join(missing(common)))
    common['probe.py']=(ROOT/'tests/eng_lt_release_probe.py').read_bytes()
    common['scene.json']=json.dumps(dict(sky=st['world']['sky'],look=st['look']),ensure_ascii=False).encode()
    for name,more in [('minimal',[]),('lighting',OPT)]:
        contents=common|{p:(ROOT/p).read_bytes() for p in more}
        readme="""LidaHaloEngine LT29 照明の検査用。Windows x64、Direct3D 11、Python 3.13、NumPy、SciPy を用意する。
全ファイルを新しいフォルダに展開し、その場所で python probe.py を実行する。
照明用の小さな場面を描き、report.json と sample.bmp を出力する。検査に失敗すると終了コードが0以外になる。
この構成に人物、ゲーム、動画、DXR、OIDN、外部SDKや制作環境は含まれない。
"""
        if more:
            readme+="""面光源用の表は work/lighting/ltc_code、環境遮蔽は work/lighting/XeGTAO。各LICENSEを同梱。
Real-Time Polygonal-Light Shading with Linearly Transformed Cosines.
Eric Heitz, Jonathan Dupuy, Stephen Hill and David Neubelt. ACM Transactions on Graphics 35(4), 2016.
XeGTAO の MainPass を専用描画器の深度・平滑化に接続し、Direct3D 11 用にコンパイル。
"""
        contents['README.txt']=readme.encode('utf-8-sig')
        report=dict(profile=name,files={s:hashlib.sha256(data).hexdigest() for s,data in contents.items()})
        path=folder/(name+'.zip')
        with zipfile.ZipFile(path.with_suffix('.tmp'),'w',compression=zipfile.ZIP_DEFLATED) as z:
            for s,data in contents.items():z.writestr(s,data)
            z.writestr('manifest.json',json.dumps(report,indent=2))
        path.with_suffix('.tmp').replace(path)
        print(path,len(contents))
if __name__=='__main__':pack()
