# Copyright (c) 2026 Lida
"""自然環境の一括設計。保存後は通常の地形・植生・配置・水の指定として編集できる。"""
from .places import SKIES

KINDS=("forest","stream","coast","alpine","kibune")


def project(kind,seed=21,density=1.,time="day",gpu=True,style="real",playable=False,plan=None):
    from ..spec import SpecError,normalize
    if plan is None:plan={}
    if not isinstance(plan,dict) or set(plan)-{"river","items","camera","start","goal","brushes"}:
        raise SpecError("plan は river、items、camera、start、goal、brushes で指定してください")
    if not isinstance(plan.get("items",[]),list):raise SpecError("plan.items は部品の配列です")
    river=None
    if "river" in plan:
        if kind!="stream":raise SpecError("plan.river は stream で指定してください")
        from .routes import River,river_cfg
        river=River(river_cfg(plan["river"]))
    if ("start" in plan or "goal" in plan) and not playable:
        raise SpecError("start・goal を使う場合は --playable を指定してください")
    if kind not in KINDS or time not in SKIES: raise SpecError("自然環境または時間帯を確認してください")
    if style not in ("real","toon") or type(gpu) is not bool: raise SpecError("style は real または toon、gpu は真偽値です")
    if type(seed) is not int or not 0<=seed<=9999: raise SpecError("seed は0〜9999の整数です")
    if type(density) not in (int,float) or not .25<=density<=2:
        raise SpecError("density は0.25〜2の倍率です")
    items=[]
    def add(t,count,inner,outer,**kw):
        k=len(items)
        items.append(dict(type=t,count=round(count*density),
                          seed=(seed+317*k)%10000,radius=[inner,outer],**kw))
        if t in ("tree","pine","rock"): items[-1]["id"]=f"{kind}_{t}_{k}"
    ground=dict(profile=kind,seed=seed,size=155,hills=7,flat=4,type="grass",color="#668b42")
    fx=dict(seed=seed,ground_material="terrain")
    sky=dict(SKIES[time])
    if kind=="forest":
        ground.update(hills=11,color="#58753a")
        add("tree",33,5,30,height=8.6,color="#538134")
        add("pine",56,9,47,height=12,color="#315e42")
        add("tree",24,24,60,height=11,color="#87a344")
        add("rock",26,3,25,size=.78,moss=.9)
        add("flowers",930,1.3,19,color="#f2cc63",color2="#ecead5",height=.27)
        add("grass",3700,1,19,height=.28,color="#719b46")
        fx.update(wet=.23,puddles=.1)
        camera=([0,4,1.92],8,8,1,37)
    elif kind=="stream":
        ground.update(hills=13,flat=2.5,color="#627c38")
        add("rock",48,2,17,size=.65,moss=.75)
        add("tree",21,7,30,height=8.,color="#64872c")
        add("pine",63,12,55,height=11)
        add("grass",2700,1,22,height=.34,color="#83a650")
        add("flowers",660,2,19,height=.18,color="#ccc4ef")
        fx.update(wet=.38)
        camera=([0,2,.53],7.2,12,12,33)
    elif kind=="coast":
        ground.update(type="sand",hills=6,color="#dbbe8a")
        add("rock",21,3.6,26,size=1.6,moss=.08,color="#847b6e")
        add("pine",19,13,46,height=7.8)
        add("grass",1250,5,30,height=.35,color="#acac67")
        fx.update(wet=.16,ground_material="auto")
        camera=([0,2,.32],7.7,31,11,33)
    elif kind=="kibune":
        from .landform import valley_axis,valley_width
        ground.update(type="grass",hills=13,flat=2,color="#5d603d")
        fx.update(wet=.24,dirt=.5,ground_material="auto",fluid=True,fluid_gpu=gpu,fluid_resident=gpu,
                  fluid_cells=192,fluid_size=30.,fluid_y=6.,fluid_depth_mm=0)
        for i in range(round(22*density)):
            y=2.3+i*1.59/density
            side=-1 if i%2 else 1
            x=valley_axis(y)+side*(valley_width(y,side)-.53-.7*(i%4))
            items.append(dict(type="rock",id=f"rapid_{i}",at=[float(x),y],size=.26+.105*(i%5),
                              seed=(seed+i*79)%10000,moss=.56,color="#676253"))
        for i,(x,y,size) in enumerate([(-2.36,1.4,.76),(-2.04,2.1,.58),(-1.7,2.7,.4),
                                       (.2,4.5,.56),(-1.04,8.3,.84)]):
            items.append(dict(type="rock",id=f"pool_{i}",at=[float(x+valley_axis(y)),y],size=size,
                              seed=(seed+i*43)%10000,moss=.43,color="#514d42"))
        camera=([.26,4.2,2.1],16.,16.7,10.2,25)
    else:
        ground.update(type="snow",color="#ebf2fe",hills=26,flat=6)
        add("pine",27,9,45,height=7.4,full=1.02)
        add("pine",21,16,55,height=11.2,full=.81)
        add("rock",30,4,34,size=1.7,moss=.68)
        add("petals",860,0,12,kind="snow",height=8.)
        fx.update(ground_material="snow",cover_mm=235,deform_footprints=True,footprint_gpu=gpu,footprint_depth_mm=49)
        camera=([0,6,4.1],11,13,-8,29)
    if kind in ("coast","stream"):
        from .landform import channel,coast
        # 岩の上面は流体の床にも反映。水際に大小の岩を置き、流れを分ける。
        for i,(u,f,size) in enumerate(((-2.2,-.76,.63),(-.85,.63,.43),(1.35,.22,.68),
                                        (2.6,-.85,.9),(4.4,.71,1.1),(6.1,-.3,.53),(8.,.5,.89))):
            if kind=="stream":
                if river is not None:
                    if i>=int(river.L/1.6):continue
                    s=river.L*(.12+.76*i/max(1,min(7,int(river.L/1.6))-1))
                    at=river.at(s,river.radius*f*.8).tolist()
                    size=min(size,river.radius*.55)
                else:
                    mid,width=channel(u,seed)
                    at=[float(mid+width*f),u]
            else:
                x=1.39*u+2.6
                at=[x,float(coast(x,seed)+1.5+f*1.7)]
                size*=1.63
            items.append(dict(type="rock",id=f"bank_{i}",at=at,seed=(seed+89+i)%10000,
                              size=size,moss=.58 if kind=="stream" else 0.,color="#716c61"))
        fx.update(fluid=True,fluid_gpu=gpu,fluid_resident=gpu,fluid_cells=160,fluid_size=24,
                  fluid_depth_mm=0,fluid_y=4 if kind=="coast" else 0)
    if river is not None:
        center=river.at(river.L*.5)
        fx.update(fluid_x=float(center[0]),fluid_y=float(center[1]))
        camera=([*center.tolist(),river.cfg["level"]+.7],8,18,13,34)
        # 散布の中心も水路に移す。水中の石は個別の座標を持つ。
        for it in items:
            if "radius" in it:it["at"]=center.tolist()
    items.extend(plan.get("items",[]))
    if time=="day": sky.update(haze=.16,sun_pitch=34,sun_yaw=-55)
    if kind=="kibune" and time=="day":
        sky.update(top="#9dc3e2",horizon="#f5f4ec",haze=.16,sun_yaw=-29,sun_pitch=52,sun_power=3.95,clouds=.26)
    target,distance,yaw,pitch,lens=camera
    data=dict(name=kind,world=dict(ground=ground,sky=sky,items=items,surfaces=fx,instancing=True,
              wind=dict(speed=2.4,yaw=-38,gust=.6)),look=dict(preset="real",aperture=0,bloom=.08),
              stills=[dict(name=kind,t=2.,size=[1280,720],camera=dict(target=target,distance=distance,
                            yaw=yaw,pitch=pitch,lens=lens))])
    if kind=="kibune":
        data["stills"][0]["size"]=[960,1280]
        if playable:
            data["character"]=dict(hair=dict(style="long"),outfit=dict(type="dress"))
            data["game"]=dict(title="川沿いの散歩",start=[5.28,-4.6],goal=dict(reach=[4.02,3.8]))
        moving=dict(data["stills"][0]["camera"],yaw=yaw-1.9,to=dict(yaw=yaw+1.9,distance=distance*.91))
        data["movie"]=dict(size=[720,960],fps=24,shots=[dict(name="river",seconds=8,camera=moving)])
        data["look"].update(outline_mm=0,reflect=.85,bloom=.048,saturation=.84,contact=.94,bounce=.87)
    if river is not None:data["world"]["river"]=river.cfg
    if "brushes" in plan:data["world"]["brushes"]=plan["brushes"]
    if "camera" in plan:
        if not isinstance(plan["camera"],dict):raise SpecError("plan.camera はカメラの指定です")
        data["stills"][0]["camera"].update(plan["camera"])
    if kind!="kibune" or "camera" in plan:
        view=data["stills"][0]["camera"]
        if any(type(view[k]) not in (int,float) for k in ("yaw","distance")):
            raise SpecError("plan.camera の yaw・distance は数値です")
        data["movie"]=dict(size=data["stills"][0]["size"],fps=24,shots=[
            dict(name=kind,seconds=6,camera=dict(view,to=dict(yaw=view["yaw"]+5,distance=view["distance"]*.92)))])
    if playable:
        if kind!="kibune":
            data["character"]=dict(hair=dict(style="long"),outfit=dict(type="dress"))
            start,goal=dict(forest=([0,-1.8],[0,2.2]),stream=([4,-4],[4,5]),
                            coast=([-4,-2],[5,-2]),alpine=([0,-3],[0,4]))[kind]
            if river is not None:
                start,goal=[river.at(river.L*q,river.radius+2.).tolist() for q in (.67,.33)]
            data["game"]=dict(title="自然の散歩",start=start,goal=dict(reach=goal))
        if "start" in plan:data["game"]["start"]=plan["start"]
        if "goal" in plan:data["game"]["goal"]["reach"]=plan["goal"]
        if kind!="kibune" or "start" in plan:
            for shot in data["stills"]+data["movie"]["shots"]:
                shot["place"]=data["game"]["start"]
    data["look"]["preset"]=style
    ground["fine_trees"]=style=="real"
    if style=="real" and kind!="kibune":
        data["look"].update(outline_mm=0,saturation=.87,contact=.84)
    from .items import check
    from .placement import identities
    normalize(data)
    list(identities(items))
    for i,it in enumerate(items):check(i,it)
    return data
