"""作品の照明。全体の時刻とカット先頭からの時刻を区別する。"""
import json
import math
from pathlib import Path
import numpy as np
from ..core.geom import lin
from ..spec import SpecError, read_design

ROLES = ("skin","hair","cloth","metal")
SIDES = ("left","right","top","bottom")
SUN = {"yaw":(-180,180),"pitch":(2,88),"intensity":(0,12)}
LOCAL = {"position":3,"range":(.01,1000),"intensity":(0,100),"shadow":bool,
         "target":("all","actor","world")}
COLOR = {"color":str,"temperature":(1000,40000)}
LIGHTS = {"directional": SUN, "point": LOCAL,
          "spot": LOCAL | {"aim":3,"inner":(0,89),"outer":(.1,89.9)},
          "area": LOCAL | {"aim":3,"size":2,"roll":(-360,360)}}
BLOOM = {"threshold":(0,64),"knee":(.001,32),"radius":(.05,6),"intensity":(0,2),
         "source":("all","emission")}
RIM = {"color":str,"intensity":(0,16),"width":(.25,24),"softness":(.01,1),
       "depth":(.001,10),"shadow":(0,1)}
SHADOWS = {"softness":(.1,6),"contact":(0,1),"ao":("native","xegtao")}
FLARE = {"intensity":(0,32),"color":str,"radius":(0,64),"bias":(0,5),
         "halo":(0,8),"ghosts":(0,12),"streak":(0,16),"length":(.001,2),
         "star":(0,16),"blades":(2,32),"angle":(-360,360),"reach":(.001,2)}
FOG = {"center":3,"radius":(.01,500),"density":(0,4),"distance":(.1,500),"sun":(0,16),"local":(0,16),
       "steps":(2,64),"color":str}
PLANE = {"point":3,"normal":3,"intensity":(0,1)}
SSR = {"intensity":(0,1),"distance":(.05,100),"thickness":(.001,.5)}
GRADE = {"ev":(-12,12),"auto":bool,"view":("srgb","aces"),"min_ev":(-12,12),
         "max_ev":(-12,12),"bright":(.001,60),"dark":(.001,60),"window":(.01,1),"lut":str}

def fail(path, desc):
    raise SpecError(f"lighting.json {path}: {desc}")

def fields(d, allowed, p):
    if not isinstance(d,dict):
        fail(p,"オブジェクトを指定してください")
    for k in d:
        if k not in allowed:
            fail(f"{p}.{k}","未定義の項目または参照先")

def number(x, lo, hi):
    return type(x) in (int,float) and lo <= x <= hi

def check(d, rules, p):
    fields(d,rules,p)
    for k,v in d.items():
        r=rules[k]
        if k=="lut":
            ok=isinstance(v,str) and Path(v).suffix.lower()=='.cube'
        elif r is str:
            import re
            ok=isinstance(v,str) and re.fullmatch('#[0-9a-fA-F]{6}',v)
        elif r is bool:
            ok=type(v) is bool
        elif type(r) is int:
            ok=isinstance(v,list) and len(v)==r and all(number(x,.001 if k=="size" else -10000,10000) for x in v)
        elif type(r[0]) is str:
            ok=v in r
        else:
            ok=number(v,*r)
        if not ok:
            fail(f"{p}.{k}",f"指定範囲を確認してください {r}")
    if "temperature" in d and "color" in d:
        fail(p,"色と色温度は片方を指定してください")

def validate(d):
    from .advanced import FEATURES,validate_features
    fields(d,(*FEATURES,"materials","version","lights","light_layers","light_mask","cuts","rim","bloom","shadows","environment","flares","fog","grade","ssr","plane","rim_materials","probes","probe_interval"),"")
    probes=d.get("probes",[])
    if not isinstance(probes,list) or len(probes)>8: fail("probes","8室までの配列を指定してください")
    if not number(d.get("probe_interval",0),0,3600): fail("probe_interval","0〜3600秒です")
    for i,room in enumerate(probes):
        p=f"probes[{i}]"
        fields(room,("map","center","half","blend","mip"),p)
        check({k:v for k,v in room.items() if k!="map"},
              dict(center=3,half=3,blend=(.001,100),mip=(0,8)),p)
        if not isinstance(room.get("map"),str) or "center" not in room or min(room.get("half",[0]))<=0:
            fail(p,"map・center・正の半幅halfが必要です")
    roles=d.get("rim_materials",{})
    if not isinstance(roles,dict) or any(not isinstance(k,str) or not k.strip() or v not in ROLES for k,v in roles.items()):
        fail("rim_materials","材質名ごとにskin、hair、cloth、metalを指定してください")
    if "environment" in d and not isinstance(d["environment"],str):
        fail("environment","変換済みの.npyが必要です")
    if type(d.get("version")) is not int or d["version"]!=1:
        fail("version","1を指定してください")
    lights=d.get("lights",[])
    if not isinstance(lights,list) or len(lights)>129:
        fail("lights","配列に方向光1灯、局所光128灯まで")
    by_id={}
    for i,l in enumerate(lights):
        p=f"lights[{i}]"
        fields(l,set().union(*LIGHTS.values(),COLOR,("id","type","keys")),p)
        name=l.get("id")
        if not isinstance(name,str) or not name.strip() or name in by_id:
            fail(p+".id","空でない一意の名前が必要です")
        kind=l.get("type")
        if not isinstance(kind,str) or kind not in LIGHTS or (kind=="directional")!=(name=="sun"):
            fail(p+".type","方向光はID sun。ほかはpoint、spot、area")
        required=dict(directional=(),point=("position",),spot=("position","aim"),area=("position","aim","size"))[kind]
        for k in required:
            if k not in l: fail(p+"."+k,"必須です")
        by_id[name]=l
    if len(by_id)-int("sun" in by_id)>128:
        fail("lights","局所光は128灯まで")
    groups=d.get("light_layers",{})
    def selection(values,allowed,p):
        if not isinstance(values,list) or any(not isinstance(v,str) or v not in allowed for v in values):
            fail(p,"登録した名前の配列を指定してください。候補 "+", ".join(allowed))
        if len(set(values))!=len(values): fail(p,"同じ名前を複数回指定できません")
    if not isinstance(groups,dict): fail("light_layers","組の名前ごとに光源IDの配列を指定してください")
    for key,ids in groups.items():
        if not isinstance(key,str) or not key.strip() or not ids:
            fail("light_layers","空でない組の名前と光源IDが必要です")
        selection(ids,by_id,"light_layers."+key)
    def layer(l,base,p):
        rules=LIGHTS[base["type"]] | COLOR
        values={k:v for k,v in l.items() if k!="keys"}
        check(values,rules,p)
        keys=l.get("keys",[])
        if not isinstance(keys,list): fail(p+".keys","配列が必要です")
        prev=-1
        for j,row in enumerate(keys):
            path=f"{p}.keys[{j}]"
            check(row, {k:v for k,v in rules.items() if k not in ("target","shadow")} | {"t":(0,1e7)}, path)
            if row.get("t",-1)<=prev or len(row)<2: fail(path,"tを秒で昇順に指定し、変更値を追加してください")
            prev=row["t"]
            if "color" in row or "temperature" in row:
                fail(path,"色は光源またはカット単位で指定してください")
        if base["type"] not in ("spot","area") or (p.startswith("cuts.") and base.get("keys")): return
        # 項目ごとの時刻が異なる場合も、全ての区間の両端で補間した値を見る。
        config=dict(inner=18.,outer=32.) | base | values
        track={"keys":[{k:v for k,v in key.items() if k in ("t","aim","position","inner","outer")} for key in keys]}
        prior=None
        for t in [0]+[key["t"] for key in keys]:
            state=sample(config,track,t,p,{})
            if base["type"]=="spot" and state["inner"]>=state["outer"]:
                fail(p,"innerはouterより小さく指定してください")
            direction=np.subtract(state["aim"],state["position"])
            closest=direction
            if prior is not None:
                step=direction-prior
                u=np.clip(-np.dot(prior,step)/max(np.dot(step,step),1e-24),0,1)
                closest=prior+u*step
            if np.linalg.norm(closest)<1e-6: fail(p,"補間中も照準と位置は離してください")
            prior=direction
    for name,l in by_id.items():
        layer({k:v for k,v in l.items() if k not in ("id","type")},l,"lights."+name)
    def effects(obj,p):
        if "light_mask" in obj:
            selection(obj["light_mask"],groups,(p+"." if p else "")+"light_mask")
        validate_features(obj,p)
        if ("plane" in obj or "plane" in d) and (obj.get("ssr") or d.get("ssr")):
            fail(p+".plane","平面反射とSSRは同時指定できません")
        if "plane" in obj:
            plane=obj["plane"]
            check(plane,PLANE,p+".plane")
            if "point" not in plane or np.linalg.norm(plane.get("normal",[0]*3))<1e-6:
                fail(p+".plane","面上の点と長さが0でない法線が必要です")
        check(obj.get("ssr",{}),SSR,p+".ssr")
        check(obj.get("grade",{}),GRADE,p+".grade")
        g=d.get("grade",{}) | obj.get("grade",{})
        if g.get("min_ev",-4)>g.get("max_ev",4): fail(p+".grade","露出の上下限が逆です")
        check(obj.get("bloom",{}),BLOOM,p+".bloom")
        fog=obj.get("fog",{})
        check(fog,FOG,p+".fog")
        active=d.get("fog",{})|fog
        if ("center" in active)!=("radius" in active): fail(p+".fog","局所霧は中心と半径を組で指定してください")
        if type(fog.get("steps",16)) is not int: fail(p+".fog.steps","整数を指定してください")
        flares=obj.get("flares",{})
        fields(flares,by_id,p+".flares")
        if len(flares)>4: fail(p+".flares","4灯まで")
        for name,v in flares.items():
            check(v,FLARE,p+".flares."+name)
            for k in ("ghosts","blades"):
                if k in v and type(v[k]) is not int: fail(p+".flares."+name+"."+k,"整数を指定してください")
        check(obj.get("shadows",{}),SHADOWS,p+".shadows")
        rim=obj.get("rim",{})
        fields(rim,(*SIDES,*ROLES),p+".rim")
        for k,v in rim.items():
            check(v,RIM if k in SIDES else {"gain":(0,8),"width":(.1,4)},p+".rim."+k)
    effects(d,"")
    cuts=d.get("cuts",{})
    if not isinstance(cuts,dict): fail("cuts","カット名ごとの設定が必要です")
    for name,cut in cuts.items():
        p="cuts."+name
        fields(cut,(*FEATURES,"lights","light_mask","rim","bloom","shadows","flares","fog","grade","ssr","plane"),p)
        effects(cut,p)
        changes=cut.get("lights",{})
        fields(changes,by_id,p+".lights")
        for k,v in changes.items():
            fields(v,(*LIGHTS[by_id[k]["type"]],*COLOR,"keys"),p+".lights."+k)
            layer(v,by_id[k],p+".lights."+k)
    return d

def references(d,spec):
    from ..film.camera import shot_frames
    movie=spec.get("movie") or {}
    shots=movie.get("shots",[])
    fps=movie.get("fps",24)
    intervals=[(v["name"],0.,float(v.get("t",.5))) for v in spec.get("stills",[])]
    intervals.extend((v["name"],f/fps,(n-1)/fps) for v,(f,n) in zip(shots,shot_frames(shots,fps)))
    for name,cut in d.get("cuts",{}).items():
        spans=[(start,length) for key,start,length in intervals if key==name]
        if not spans: fail("cuts."+name,"作品に該当するカットがありません")
        for source in d.get("lights",[]):
            changes=cut.get("lights",{}).get(source["id"])
            if not changes or source["type"] not in ("spot","area"):continue
            for start,length in spans:
                times={0.,length}
                times.update(k["t"]-start for k in source.get("keys",[]))
                times.update(k["t"] for k in changes.get("keys",[]))
                prev=None
                path="cuts."+name+".lights."+source["id"]
                for t in sorted(u for u in times if 0<=u<=length):
                    x=combined(dict(inner=18.,outer=32.),source,changes,start+t,t,{})
                    if source["type"]=="spot" and x["inner"]>=x["outer"]:
                        fail(path,"合成後のinnerはouterより小さく指定してください")
                    direction=np.subtract(x["aim"],x["position"])
                    if prev is not None:
                        step=direction-prev
                        u=np.clip(-np.dot(prev,step)/max(np.dot(step,step),1e-24),0,1)
                        if np.linalg.norm(prev+u*step)<1e-6: fail(path,"合成後の照準が位置を通過します")
                    if np.linalg.norm(direction)<1e-6:fail(path,"合成後の照準と位置が一致します")
                    prev=direction
    return d

def check_luts(folder,d):
    root=Path(folder).resolve()
    for obj in [d,*d.get("cuts",{}).values()]:
        lut=obj.get("grade",{}).get("lut")
        if lut:
            path=(root/lut).resolve()
            if not path.is_relative_to(root) or not path.is_file(): fail("grade.lut","作品内の.cubeファイルを指定してください")

def load(folder,spec):
    if not (Path(folder)/"lighting.json").exists(): return None
    d=references(read_design(folder,"lighting"),spec)
    check_luts(folder,d)
    if d.get("probes"):
        from .environment import Rooms
        d["_rooms"]=Rooms(folder,d["probes"],d.get("probe_interval",0))
    if "environment" in d:
        from .environment import asset
        d["_hdr"]=asset(folder,d["environment"])
    return d

def _saved_lighting(path):
    from ..graphics import read_saved_bytes, save_state
    state = save_state(path)
    if state is None:
        return None, None
    raw = read_saved_bytes(path, label="lighting.json")
    if save_state(path) != state:
        fail("lighting", "読み込み中に変更されました。開き直してください")
    return state, raw


def save(folder,d,spec,*,before=None,sources=()):
    from ..graphics import read_saved_bytes, save_json_text
    from .environment import Rooms
    path=Path(folder)/"lighting.json"
    if before is None:
        before = _saved_lighting(path)
    if isinstance(d,dict) and (isinstance(d.get("_hdr"),np.ndarray) or isinstance(d.get("_rooms"),Rooms)):
        d={k:v for k,v in d.items() if k not in ("_hdr","_rooms")}
    references(validate(d),spec)
    check_luts(folder,d)
    if "environment" in d:
        from .environment import asset
        asset(folder,d["environment"])
    if d.get("probes"): Rooms(folder,d["probes"],0)
    text=json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+"\n"
    for source, raw in sources:
        if read_saved_bytes(source, label=source.name) != raw:
            fail("lighting", f"検査中に {source.name} が変更されました。開き直してください")
    if _saved_lighting(path) != before:
        fail("lighting","保存中に lighting.json が変更されました。再読込してから保存してください")
    try:
        save_json_text(path, text, before[0])
    except ValueError as error:
        fail("lighting", str(error))

def color(l):
    if "temperature" not in l: return l.get("color","#ffffff")
    # 黒体の可視域をRGB三波長で近似し、白色点を6500Kに合わせる。
    nm=np.array([610.,550.,460.])
    c=np.expm1(1.43878e7/(nm*6500))/np.expm1(1.43878e7/(nm*l["temperature"]))
    c=c/c.max()
    return "#%02x%02x%02x"%tuple(np.rint(255*np.where(c<=.0031308,12.92*c,1.055*c**(1/2.4)-.055)).astype(int))

def sample(base, layer, time, origin, source):
    out=base.copy()
    for key,v in layer.items():
        if key=="keys": continue
        if key in COLOR:
            other="temperature" if key=="color" else "color"
            out.pop(other,None)
            source.pop(other,None)
        out[key]=v
        source[key]=origin
    keys=layer.get("keys",[])
    for k in sorted(set().union(*keys)-{"t"}):
        track=[(a["t"],a[k]) for a in keys if k in a]
        if track[0][0]>0: track.insert(0,(0,out[k]))
        val=track[-1][1]
        for (t,x),(u,y) in zip(track,track[1:]):
            if time<=u:
                delta=np.asarray(y)-x
                if k in ("yaw","roll"): delta=(delta+180)%360-180
                val=np.asarray(np.asarray(x)+delta*((time-t)/(u-t))).tolist()
                if k=="yaw": val=(val+180)%360-180
                break
        out[k]=val
        source[k]=origin+".keys"
    return out

def combined(base,source,changes,t,local,origins):
    current=sample(base,source,t,"lighting",origins)
    # カット最初のキーまでの補間元は、カット開始時に固定する。
    if changes.get("keys") and source.get("keys"):
        initial=sample(base,source,max(0.,t-local),"lighting",{})
        for k in set().union(*changes["keys"])-{"t"}:
            if k not in changes:current[k]=initial[k]
    return sample(current,changes,local,"cut",origins)

def resolve(d,sky,look,lamps,t,shot=None,local=None):
    if not d or look["preset"]=="clay": return sky,look,lamps,{}
    if not number(t,0,1e7) or local is not None and not number(local,0,1e7):
        fail("time","時刻は0秒以上")
    cut=d.get("cuts",{}).get(shot,{})
    newsky=dict(sky)
    rows=list(lamps)
    report={"lights":[],"inherited":len(rows),"cut":shot,"time":t}
    groups=d.get("light_layers",{})
    mask=cut.get("light_mask",d.get("light_mask"))
    excluded=set()
    if mask is not None:
        # 組に属さない共通灯、背景の灯りは常時残す。光源の登録順は維持。
        excluded={i for ids in groups.values() for i in ids}-{i for key in mask for i in groups[key]}
        report.update(light_mask=mask,excluded=sorted(excluded))
    for l in d.get("lights",[]):
        name=l["id"]
        if name in excluded:
            if name=="sun": newsky["sun_power"]=0.
            continue
        base=(dict(yaw=sky["sun_yaw"],pitch=sky["sun_pitch"],intensity=sky["sun_power"],color=sky["sun_color"])
              if name=="sun" else dict(intensity=1.,range=6.,shadow=True,target="all",color="#ffffff"))
        if l["type"]=="spot": base.update(inner=18.,outer=32.)
        if l["type"]=="area": base["roll"]=0.
        src=dict.fromkeys(base,"world" if name=="sun" else "default")
        x=combined(base,l,cut.get("lights",{}).get(name,{}),t,t if local is None else local,src)
        if "aim" in x and np.linalg.norm(np.subtract(x["aim"],x["position"]))<1e-6:
            fail(name,"補間した照準と位置が重なっています")
        if x["type"]=="spot" and x["inner"]>=x["outer"]:
            fail(name,"補間したinnerがouter以上です")
        rgb=color(x)
        if name=="sun":
            newsky.update(sun_yaw=x["yaw"],sun_pitch=x["pitch"],sun_color=rgb,sun_power=x["intensity"])
            if "color" in l or "temperature" in l or src.get("color")=="cut" or src.get("temperature")=="cut":
                newsky["_direct"]=True
        else:
            rows.append((*x["position"],lin(rgb),x["intensity"],x["range"],x))
        report["lights"].append(dict(values=x,rgb=rgb,source=src))
    bloom=d.get("bloom",{})|cut.get("bloom",{})
    rim={k:d.get("rim",{}).get(k,{})|cut.get("rim",{}).get(k,{}) for k in SIDES+ROLES
         if k in d.get("rim",{}) or k in cut.get("rim",{})}
    shadows=d.get("shadows",{})|cut.get("shadows",{})
    opts=dict(look)
    if "_hdr" in d: opts["_hdr"]=d["_hdr"]
    if "intensity" in bloom: opts["bloom"]=bloom["intensity"]
    if "contact" in shadows: opts["contact"]=shadows["contact"]
    ssr=d.get("ssr",{}) | cut.get("ssr",{})
    if "_rooms" in d:
        opts["_rooms"]=d["_rooms"]
        opts["reflect"]=1.
    if ssr: opts["reflect"]=ssr.get("intensity",1.)
    plane=cut.get("plane",d.get("plane",{}))
    if plane:
        if ssr: fail("plane","平面反射とSSRは同時指定できません")
        opts["reflect"]=plane.get("intensity",1.)
    settings=dict(bloom=bloom,rim=rim,shadows=shadows,ssr=ssr,plane=plane)
    fog=d.get("fog",{})|cut.get("fog",{})
    flares=cut.get("flares",d.get("flares",{}))
    if excluded: flares={k:v for k,v in flares.items() if k not in excluded}
    from .advanced import FEATURES
    settings.update({k:cut.get(k,d.get(k)) for k in FEATURES if k in cut or k in d})
    opts["_lighting"]=dict(settings,seconds=t,fog=fog,flares=flares,lights=report["lights"])
    report.update(fog=fog,flares=flares,grade=d.get("grade",{})|cut.get("grade",{}))
    report.update(settings,materials=d.get("materials",{}),probes=d.get("probes",[]),rim_materials=d.get("rim_materials",{}))
    return newsky,opts,rows,report

def register(add):
    def run(a):
        from ..cli import _read_project
        project, original, spec = _read_project(a.project)
        folder = project.parent
        if (a.sequence and not (a.exr or a.trace)) or (a.start and not a.sequence):
            fail("grade","--sequence は --exr または --trace と併用し、--start は連番で指定してください")
        if a.preserve_lines and not a.denoise:
            fail("trace","--preserve-lines は --denoise と併用してください")
        if a.trace:
            from .path_output import run as trace
            return trace(folder,spec,a)
        if a.denoise or a.resume:
            fail("trace","--denoise と --resume は --trace と併用してください")
        if a.audit:
            from .audit import audit
            return audit(*a.audit)
        if a.exr:
            if a.sequence and a.cut: fail("grade","--cut は静止画で指定してください")
            from .output import output
            return output(folder,spec,a)
        if a.bake:
            from .environment import convert
            source,name=a.bake
            target=(folder/name).resolve()
            if not target.is_relative_to(folder): fail("environment","作品内に保存してください")
            return convert(source,target,a.yaw,a.samples)
        if a.apply:
            from ..graphics import read_for_save, read_saved_bytes
            # 灯りの計算中に別保存された版を保存直前の原本と取り違えない。
            before = _saved_lighting(folder / "lighting.json")
            source = Path(a.apply)
            raw = read_saved_bytes(source, label="照明の設定")
            data = read_for_save(raw.decode("utf-8-sig"))
            references(validate(data),spec)
        else:
            data=load(folder,spec)
        if a.cut:
            references({"cuts":{a.cut:{}}},spec)
        from .. import world
        sky=spec["world"]["sky"]
        if isinstance(sky,str): sky=world.SKIES[sky]
        _,look,_,info=resolve(data,sky,spec["look"],[],a.time,a.cut,a.local)
        # CLI は世界を生成しないので、配置から生まれる灯数を報告しない。
        if info: info["inherited"]=None
        if a.apply:
            save(folder, data, spec, before=before, sources=((project, original), (source, raw)))
        return dict(checked=True,scope="lighting.json",enabled=data is not None,
                    resolved=info,bloom=look["bloom"],quality="未確認")
    p=add("lighting",run,"照明の保存と指定時刻の確認")
    actions=p.add_mutually_exclusive_group()
    actions.add_argument("--apply",metavar="JSON")
    actions.add_argument("--bake",nargs=2,metavar=("HDR","OUT.npy"))
    actions.add_argument("--audit",nargs=3,metavar=("PNG_DIR","BOXES","REPORT"))
    actions.add_argument("--exr",metavar="OUT")
    actions.add_argument("--trace",metavar="OUT")
    p.add_argument("--backend",choices=["auto","cpu","dxr"],default="auto")
    p.add_argument("--spp",type=int,default=4)
    p.add_argument("--bounces",type=int,default=2)
    p.add_argument("--seed",type=int,default=47)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--denoise",action="store_true")
    p.add_argument("--preserve-lines",action="store_true")
    p.add_argument("--sequence",action="store_true")
    p.add_argument("--start",type=int,default=0)
    p.add_argument("--yaw",type=float,default=0.)
    p.add_argument("--samples",type=int,default=64)
    p.add_argument("--time",type=float,default=0.)
    p.add_argument("--local",type=float)
    p.add_argument("--cut")
