# Copyright (c) 2027 Lida
"""制作計算と下見は別プロセスで実行し、画面を止めない。"""
import json
from pathlib import Path
import subprocess
import tempfile
import sys
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from datetime import datetime
from . import Climate, PARTS
from .art import Art
from .physics import Physics
from .glands import Detail
from .__main__ import PRESETS


def open_desk(project=None, *, check=False,tear_start=False,water_start=False):
    from PIL import Image, ImageTk
    root = tk.Tk()
    root.title("LidaHaloEngine   /   発汗・涙・雨・シャワー・プール")
    root.configure(bg="#edf2f6")
    left = ttk.Frame(root,padding=18)
    left.grid(row=0,column=0,sticky="ns")
    right = ttk.Frame(root,padding=18)
    right.grid(row=0,column=1,sticky="nsew")
    root.columnconfigure(1,weight=1)
    root.rowconfigure(0,weight=1)
    path = tk.StringVar(value=project or "projects/lida")
    ttk.Label(left,text="発汗・涙と水滴",font=("",16,"bold")).grid(row=0,columnspan=3,sticky="w")
    ttk.Entry(left,textvariable=path,width=30).grid(row=1,columnspan=2,sticky="ew",pady=8)
    def choose():
        folder = filedialog.askdirectory()
        if folder: path.set(folder)
    ttk.Button(left,text="作品",command=choose,width=6).grid(row=1,column=2)
    names = {"運動":"run","安静":"rest","緊張":"stress","辛味":"spicy"}
    preset = ttk.Combobox(left,values=list(names),state="readonly")
    preset.grid(row=2,columnspan=3,sticky="ew",pady=5)
    fields,areas = {},{}
    tabs = ttk.Notebook(left)
    tabs.grid(row=3,columnspan=3,sticky="ew",pady=5)
    def controls(title,items,group):
        box = ttk.Frame(tabs,padding=9)
        tabs.add(box,text=title)
        for i,(key,label,lo,hi) in enumerate(items):
            v = group[key] = tk.DoubleVar()
            ttk.Label(box,text=label).grid(row=i,column=0,sticky="w",pady=5)
            ttk.Scale(box,from_=lo,to=hi,length=136,variable=v,
                      command=lambda x,v=v,k=key:v.set(round(float(x),0 if k in ("free","resolution") else 2))).grid(row=i,column=1,padx=7)
            ttk.Entry(box,width=7,textvariable=v).grid(row=i,column=2)
        return box
    controls("発汗",[
        ("air","気温 °C",5,42),("rh","湿度 %",0,100),("wind","風速 m/s",.05,8),
        ("par","活動倍率 PAR",1,6),("clo","着衣 clo",0,2),("minutes","経過 分",1,120),
        ("stress","緊張",0,1),("taste","辛味",0,1),("manual","加算 g/m²/h",0,2000)],fields)
    controls("物理",[
        ("advancing","前進接触角 °",30,125),("receding","後退接触角 °",10,115),
        ("retention","保持係数",.05,2),("drag","粘性抵抗係数",40,2000),
        ("fabric","布の保水 g/m²",0,300),("cooling","蒸発補正",0,1),
        ("step","熱計算の刻み 秒",.5,10)],fields)
    pores = controls("汗腺",[
        ("density","汗腺密度 倍",0,2),("pulse","間欠周期 秒",0,60),
        ("lumen","一時保持量 nL",0,10),("catchment","集水範囲 mm",0,40)],fields)
    ttk.Label(pores,wraplength=295,text="周期0で連続分泌。間欠は0.5秒以上。集水範囲0は部位全体、"
              "正の値は肌の上をたどる距離です。").grid(row=6,columnspan=3,sticky="w",pady=10)
    controls("演出",[
        ("amount","汗量倍率",0,4),("minimum","最低濡れ量",0,1),
        ("flow","流速倍率",0,3),("shine","反射・集光",0,3),("lens","屈折の変位",0,2),
        ("style","写実 → アニメ",0,1),("gain","粒径倍率",0,5),
        ("framing","顔の画面比",.12,1.2),("yaw","カメラ角度",-90,90)],fields)
    hair = controls("滴と髪",[
        ("free","流体で解く滴数",0,12),
        ("resolution","滴の解像度",3,6),("accel_ms","加速度の窓 ms",0,50),
        ("adhesion","髪と肌の付着",0,4),("clump","毛束間の付着",0,4),
        ("diameter_um","毛の直径 µm",0,200),
        ("dry_gpa","乾燥時 GPa",.1,15),("wet_gpa","濡れた時 GPa",.1,15)],fields)
    ttk.Label(hair,wraplength=304,text="直径0は標準の付着。10〜200 µmで毛の曲げを考慮します。"
              "加速度の窓は待機中の不要な飛沫を抑えます。").grid(row=8,columnspan=3,pady=6)
    cloth = controls("布地",[
        ("thickness_mm","布の厚さ mm",.05,6),("ratio","拡散の縦横比",.1,12),
        ("wick","布の吸水・浸透",0,5),("diffusion","布と髪の拡散",0,5),
        ("drying","布と髪の乾燥",0,5),("stain","濡れ色の強さ",0,1)],fields)
    ttk.Label(cloth,wraplength=290,text="「物理」の布の保水容量も使います。肌側へ2 mgを置き、"
              "80 mm角の布に広がる様子を8秒間計算します。").grid(row=6,columnspan=3,pady=8)
    trial = ttk.Button(cloth,text="布の試験片を作る",command=lambda:start(3))
    trial.grid(row=7,columnspan=3,sticky="ew")
    sweep = fields["sweep"] = tk.IntVar()
    ttk.Checkbutton(pores,text="動く面と飛沫の連続衝突判定",variable=sweep).grid(
        row=7,columnspan=3,sticky="w",pady=4)
    wet = ttk.Frame(tabs,padding=10)
    tabs.add(wet,text="濡れ")
    def protect():
        for key in ("wet_hair","wet_cloth"): fields[key].set(0)
    for i,(key,label) in enumerate([("wet_hair","髪を濡らす"),("wet_cloth","衣服を濡らす")]):
        fields[key] = tk.IntVar()
        ttk.Checkbutton(wet,text=label,variable=fields[key]).grid(row=i,sticky="w",pady=6)
    ttk.Button(wet,text="肌の汗だけにする",command=protect).grid(row=2,sticky="ew",pady=8)
    ttk.Label(wet,wraplength=292,text="外した部位では水移り、濡れ色、付着を止めます。"
              "発汗量の計算や着衣の断熱には影響しません。床への滴下は「滴下」で選べます。").grid(row=3)
    wetting = ttk.Combobox(wet,values=("共通の濡れ・軽量","共通の濡れ・高精度","従来の汗"),
                           state="readonly",width=23)
    wetting.grid(row=5,sticky="ew",pady=5)
    wet_cache = tk.BooleanVar()
    ttk.Checkbutton(wet,text="全コマの滴を焼き込む（wet.hwc）",variable=wet_cache).grid(
        row=6,sticky="w",pady=4)
    from .cleft import Settings as Chest
    chest_values = {}
    chest_tab = controls("胸部",[("press","左右から寄せる",0,1),
        ("release","解放 秒（−1で保持）",-1,6),("shadow","近接陰影",0,1),
        ("water","試験水 μL",0,50)],chest_values)
    def set_chest(config):
        for key,v in chest_values.items(): v.set(getattr(config,key))
    ttk.Button(chest_tab,text="寄せて1秒後に解放・試験水を追加",
               command=lambda:set_chest(Chest(.9,1.,.8,14.))).grid(row=4,columnspan=3,sticky="ew",pady=5)
    ttk.Button(chest_tab,text="影だけに戻す",command=lambda:set_chest(Chest())).grid(
        row=5,columnspan=3,sticky="ew",pady=4)
    ttk.Label(chest_tab,wraplength=290,text="寄せと解放は動画で確認します。試験水は初回の接触時に一度だけ加算。"
              "0 なら汗や外から届く水だけを扱います。接触部の肌が残る衣装で使います。").grid(
        row=6,columnspan=3,sticky="w",pady=8)
    drip_values = {}
    drip = controls("滴下",[
        ("drop-mm","目標直径 mm",.5,8),("fill","成長 秒",.1,5),("bow","下見の前傾 °",0,85),
        ("floor-z","床の高さ m",-1,2),("splash","飛沫倍率",0,3)],drip_values)
    def choice(row,label,values):
        ttk.Label(drip,text=label).grid(row=row,column=0,sticky="w",pady=5)
        sel = ttk.Combobox(drip,values=values,state="readonly",width=17)
        sel.grid(row=row,column=1,columnspan=2,sticky="ew")
        return sel
    site = choice(5,"滴下位置",("なし","姿勢で自動","鼻先","あご"))
    ground = choice(6,"床",("なし","タイル","木","布"))
    shot = choice(7,"下見のカメラ",("顔","最初の滴を追う","床に寄る"))
    def demonstrate():
        site.current(2)
        ground.current(1)
        shot.current(1)
        drip_values["bow"].set(65)
        drip_values["drop-mm"].set(4)
        drip_values["fill"].set(.8)
    ttk.Button(drip,text="下見用に鼻先 → 床をセット",command=demonstrate).grid(row=8,columnspan=3,sticky="ew",pady=6)
    breakup = {}
    detail_tab = controls("分裂",[("slow","破断時間倍率",1,500)],breakup)
    pinch = tk.BooleanVar()
    satellites = tk.BooleanVar()
    ttk.Checkbutton(detail_tab,text="液橋の破断を計算する",variable=pinch).grid(
        row=1,columnspan=3,sticky="w",pady=8)
    skin = ttk.Combobox(detail_tab,values=("肌の設定を使う","前進角・乾いた手首","前進角・濡れた手首"),state="readonly")
    device = ttk.Combobox(detail_tab,values=("薄膜・自動選択","薄膜・CPU","薄膜・GPU 優先"),state="readonly")
    ttk.Checkbutton(detail_tab,text="破断時の衛星滴を許可",variable=satellites).grid(
        row=2,columnspan=3,sticky="w",pady=4)
    skin.grid(row=3,columnspan=3,sticky="ew",pady=5)
    device.grid(row=4,columnspan=3,sticky="ew",pady=5)
    ttk.Label(detail_tab,wraplength=295,text="滴下位置を選び、共通の濡れで計算します。1倍ではコマ間に切れる場合があります。くびれの下見は180倍が目安です。手首の実測値は前進角だけに適用します。").grid(
        row=5,columnspan=3,sticky="w",pady=8)
    from .tears import MODES,EASING,Settings
    tear_values = {}
    tear_tab = controls("涙",[
        ("left","本人の左目",0,4),("right","本人の右目",0,4),("rate","供給 mg/秒",0,40),
        ("diameter","滴の直径 mm",.5,4),("initial","初めの溜まり",0,1),
        ("spread","頬の流速倍率",0,3),("gain","涙の表示倍率",0,4),
        ("start","開始 秒",0,15),("blink","瞬き 秒（自動 −1）",-1,15)],tear_values)
    tear_mode = ttk.Combobox(tear_tab,values=("涙なし","うるうる・こらえる","一筋ずつ","瞬きであふれる","ぽろぽろ","号泣"),
                             state="readonly",width=18)
    tear_mode.grid(row=9,columnspan=2,sticky="ew",pady=3)
    only = tk.BooleanVar()
    ttk.Checkbutton(tear_tab,text="涙だけ",variable=only).grid(row=9,column=2)
    mood = ttk.Combobox(tear_tab,values=("通常の下見","悲しみ","喜び"),state="readonly",width=12)
    mood.grid(row=10,columnspan=3,sticky="ew",pady=2)
    ocular_tab = controls("涙膜・手",[
        ("basal","基礎分泌 µL/分",0,10),("evaporation","角膜の蒸発 倍",0,10),
        ("patency_left","左の涙道 通水性",0,1),("patency_right","右の涙道 通水性",0,1),
        ("pump","瞬きポンプ 倍",0,2),("wipe_strength","拭き取りの強さ",0,10),
        ("wipe_time","拭う時刻 秒",0,15)],tear_values)
    wipe = ttk.Combobox(ocular_tab,values=("自動演技なし","左手で左頬を拭う","右手で右頬を拭う"),
                        state="readonly",width=25)
    wipe.grid(row=7,columnspan=3,sticky="ew",pady=4)
    ttk.Label(ocular_tab,text="「涙」で演出を選択。作品のカットでは作品の手を使います。",
              wraplength=290).grid(row=8,columnspan=3,sticky="w",pady=4)
    acting_tab = controls("涙演出",[
        ("corner","目頭 −1 ／ 目尻 1",-1,1),("side","頬の外側へ",0,1),
        ("hold","溜める 秒",0,4),("duration","加減速 秒",.01,5)],tear_values)
    easing = ttk.Combobox(acting_tab,state="readonly",values=(
        "物理に任せる","イーズイン・遅く始める","イーズアウト・早く立ち上げる",
        "イーズインアウト・滑らかに加速","途中で止める・加速して減速"))
    easing.grid(row=4,columnspan=3,sticky="ew",pady=5)
    ttk.Label(acting_tab,wraplength=310,text="左右は本人基準。各滴があふれた瞬間から、溜めと加減速を適用します。"
              "自由落下に移ると重力で落ちます。").grid(row=5,columnspan=3,sticky="w",pady=6)
    chemistry = controls("眼表面",[
        ("lipid_nm","初期脂質厚 nm",0,200),("osmolarity","初期濃度 mOsm/L",100,600),
        ("permeability","浸透透過率 倍",0,10),("reflux","逆流のしやすさ",0,1),
        ("pressure","鼻側の逆圧 cmH₂O",0,30)],tear_values)
    ttk.Label(chemistry,text="指と頬の拭き取り校正").grid(row=5,columnspan=3,sticky="w",pady=5)
    profile = ttk.Combobox(chemistry,state="readonly",values=("標準","水の接触角で補正"))
    profile.grid(row=6,columnspan=2,sticky="ew")
    custom = tk.StringVar()
    def pick_profile(name=None):
        if not name: name = filedialog.askopenfilename(title="拭き取りの校正",filetypes=[("校正 JSON","*.json")])
        if not name: return
        from .wipe_fit import load_profile
        try: load_profile(name)
        except ValueError as e:
            info.set(str(e))
            return
        custom.set(name)
        profile.configure(values=("標準","水の接触角で補正",Path(name).name))
        profile.current(2)
    def fit_profile():
        import csv
        from .wipe_fit import calibrate
        source = filedialog.askopenfilename(title="指と頬の測定表",filetypes=[("測定 CSV","*.csv")])
        if not source: return
        name = filedialog.asksaveasfilename(title="校正結果を新規保存",defaultextension=".json",
                                            filetypes=[("校正 JSON","*.json")])
        if not name: return
        try:
            result = calibrate(source,name)
        except FileExistsError:
            info.set("同じ名前の校正結果があります。新しい名前を指定してください。")
            return
        except (ValueError,OSError,csv.Error) as e:
            info.set(str(e))
            return
        pick_profile(name)
        check = result["check"]
        info.set(f"拭き取りを {result['fit']['count']} 件で校正しました。"+
                 (f"検証 {check['count']} 件、手への移動量の二乗平均平方根誤差 {check['hand_rmse_mg']:.4g} mg"
                  if check else "独立検証の行はありません。"))
    ttk.Button(chemistry,text="読込",command=pick_profile).grid(row=6,column=2)
    ttk.Button(chemistry,text="測定 CSV から校正して使う",command=fit_profile).grid(
        row=8,columnspan=3,sticky="ew",pady=5)
    ttk.Label(chemistry,wraplength=305,text="状態保存で涙膜・脂質・濃度の分布図を出力します。"
              "逆流は涙道に入った水だけを戻します。").grid(row=7,columnspan=3,sticky="w",pady=6)
    def tear_demo():
        clear_water()
        wipe.current(0)
        easing.current(0)
        profile.current(0)
        for key,v in tear_values.items(): v.set(getattr(Settings(),key))
        tear_mode.current(3)
        mood.current(1)
        only.set(True)
        protect()
        site.current(0)
        ground.current(0)
        shot.current(0)
        wetting.current(0)
        pinch.set(False)
        motion.current(0)
        for key,value in dict(left=1,right=0,rate=8,diameter=2.45,initial=.55,spread=.48,gain=1.32,
                              start=0,blink=.8).items(): tear_values[key].set(value)
        fields["framing"].set(1.18)
        fields["yaw"].set(-5)
        fields["gain"].set(2.)
        drip_values["bow"].set(0)
    ttk.Button(tear_tab,text="左目の瞬きと涙をセット → 動画",command=tear_demo).grid(
        row=11,columnspan=3,sticky="ew",pady=3)
    def outer_demo():
        tear_demo()
        for key,value in dict(corner=.82,side=.46,hold=.23,duration=.58).items():
            tear_values[key].set(value)
        easing.current(3)
        duration.current(0)
        fps.current(0)
        save_state.set(True)
        fields["yaw"].set(-3)
    ttk.Button(acting_tab,text="目尻に溜めて頬を伝う設定 → 動画",command=outer_demo).grid(
        row=6,columnspan=3,sticky="ew",pady=5)
    def wipe_demo():
        tear_demo()
        wipe.current(1)
        duration.current(0)
        fps.current(0)
        save_state.set(True)
        wetting.current(1)
        tear_values["wipe_strength"].set(3.)
    ttk.Button(ocular_tab,text="左目の涙を拭う設定 → 動画",command=wipe_demo).grid(
        row=9,columnspan=3,sticky="ew",pady=3)
    from .sources import Water,OPTIONS
    water_values = {}
    water_tab = controls("水源",[(k,OPTIONS[k][2].split("（")[0],a,b) for k,a,b in [
        ("rain",0,200),("water_wind",-6,6),("shower",0,20),("shower_angle",1,45),
        ("shower_x",-1,1),("shower_y",-1,1),("pool",0,2),("pool_end",0,2),
        ("water_start",0,5),("water_seconds",0,10)]],water_values)
    pool_on,change_level,stop_sweat = tk.BooleanVar(),tk.BooleanVar(),tk.BooleanVar()
    flags = ttk.Frame(water_tab)
    flags.grid(row=10,columnspan=3,sticky="ew")
    for flag,title in [(pool_on,"プール"),(change_level,"水位変化"),(stop_sweat,"発汗を止める")]:
        ttk.Checkbutton(flags,text=title,variable=flag).pack(side="left")
    def clear_water():
        for key,var in water_values.items():
            var.set({"pool":1.46,"pool_end":.98}.get(key,getattr(Water(),key)))
        for flag in (pool_on,change_level,stop_sweat): flag.set(False)
    def water_demo(kind):
        clear_water()
        stop_sweat.set(True)
        # 髪・布の保護、涙、材質、画質の指定は維持。
        fields["yaw"].set(-8)
        fields["framing"].set(.7)
        if kind=="rain":
            water_values["rain"].set(110)
            water_values["water_wind"].set(2.3)
        elif kind=="shower":
            water_values["shower"].set(7)
            water_values["shower_y"].set(-.09)
        else:
            pool_on.set(True)
            change_level.set(True)
            water_values["water_seconds"].set(1.8)
    for i,(label,key) in enumerate([("雨","rain"),("シャワー","shower"),("プール","pool")]):
        ttk.Button(water_tab,text=label,command=lambda k=key:water_demo(k)).grid(row=11,column=i,sticky="ew",pady=4)
    ttk.Button(water_tab,text="水源をすべてオフ",command=clear_water).grid(row=12,columnspan=3,sticky="ew")
    ttk.Label(water_tab,text="秒数 0 で連続散水。水位変化は秒数を指定。\n髪と衣服の保護は「濡れ」で設定します。").grid(
        row=13,columnspan=3,sticky="w",pady=3)
    output_tab = ttk.Frame(tabs,padding=12)
    tabs.add(output_tab,text="出力")
    def options(row,label,values):
        ttk.Label(output_tab,text=label).grid(row=row,column=0,pady=6,sticky="w")
        v = ttk.Combobox(output_tab,values=values,state="readonly",width=20)
        v.current(0)
        v.grid(row=row,column=1,padx=10)
        return v
    motion = options(0,"動き",("待機","歩く","走る","回転","ジャンプ","作品のカットを使用"))
    duration = options(1,"下見の秒数",("3","1","2","5","10","30","60"))
    fps = options(2,"下見の fps",("24","25","30","48","50","60"))
    size = options(3,"下見の一辺 px",("800","512","1024","1536","2048"))
    look = options(4,"人物の描画",("演出に合わせる","写実","トゥーン","無地"))
    save_glands,save_state,wetmap = tk.BooleanVar(),tk.BooleanVar(),tk.BooleanVar()
    ttk.Checkbutton(output_tab,text="個別の汗腺を保存",variable=save_glands).grid(
        row=5,columnspan=2,sticky="w",pady=3)
    ttk.Checkbutton(output_tab,text="滴・布・毛髪の状態を保存",variable=save_state).grid(
        row=6,columnspan=2,sticky="w",pady=3)
    accuracy = options(7,"水の時間刻み",("標準","細かい","さらに細かい"))
    ttk.Checkbutton(output_tab,text="水分の分布図を保存",variable=wetmap).grid(
        row=8,columnspan=2,sticky="w",pady=2)
    ttk.Label(output_tab,wraplength=300,text="作品のカットではカメラ・秒数・fps・画面サイズを"
              "作品から読み、汗量は一定です。複雑な変化は JSON で指定できます。").grid(
                  row=9,columnspan=2,sticky="w",pady=6)
    regional = ttk.Frame(tabs,padding=8)
    tabs.add(regional,text="部位")
    ttk.Label(regional,text="表示倍率  0 で隠す ／ 1 が基準 ／ 最大 4").grid(row=0,columnspan=4)
    for i,(key,name) in enumerate(zip(PARTS,"頭 首 胸 背中 骨盤 左肩 左腕 左手 右肩 右腕 右手 左太腿 左すね 左足 右太腿 右すね 右足".split(),strict=True)):
        col,row = 2*(i//9),1+i%9
        areas[key] = tk.DoubleVar(value=1.)
        ttk.Label(regional,text=name).grid(row=row,column=col,padx=6,pady=5,sticky="w")
        ttk.Spinbox(regional,from_=0,to=4,increment=.1,width=6,textvariable=areas[key]).grid(row=row,column=col+1)
    def face_only():
        protect()
        for name,var in areas.items(): var.set(float(name=="head"))
    ttk.Button(wet,text="頭の汗だけにする（部位も変更）",command=face_only).grid(row=4,sticky="ew",pady=8)
    def select(event=None):
        data = PRESETS[names[preset.get()]]
        for k,v in vars(Climate(**data["climate"])).items(): fields[k].set(v)
        fields["minutes"].set(data.get("phases",[{"seconds":900}])[0]["seconds"]/60)
    preset.current(0)
    preset.bind("<<ComboboxSelected>>",select)
    select()
    def reset():
        clear_water()
        set_chest(Chest())
        for k,v in dict(**vars(Art()),**vars(Physics()),**vars(Detail()),yaw=14,framing=.7).items():
            if k in fields: fields[k].set(v)
        for v in areas.values(): v.set(1.)
        for sel in (site,ground,shot,wetting,skin,device): sel.current(0)
        pinch.set(False)
        tear_mode.current(0)
        wipe.current(0)
        easing.current(0)
        profile.current(0)
        mood.current(0)
        only.set(False)
        for key,v in tear_values.items(): v.set(getattr(Settings(),key))
        satellites.set(True)
        breakup["slow"].set(1.)
        for v,x in zip(drip_values.values(),(3.,.8,0.,0.,1.),strict=True): v.set(x)
    reset()
    ttk.Button(left,text="物理・演出・部位を初期値に戻す",command=reset).grid(row=14,columnspan=3,sticky="ew")
    icon = tk.BooleanVar()
    effect = ttk.Combobox(left,values=("一定","徐々に発汗","消えていく","出てから消える"),state="readonly",width=16)
    effect.current(0)
    ttk.Label(left,text="動画の変化").grid(row=12,column=0,sticky="w")
    effect.grid(row=12,column=1,columnspan=2,pady=5)
    ttk.Checkbutton(left,text="漫画の汗記号も表示",variable=icon).grid(row=15,columnspan=3,sticky="w",pady=6)
    info = tk.StringVar(value="作品を選び、静止画か動画を作成してください")
    progress = ttk.Progressbar(right,mode="determinate")
    progress.pack(fill="x")
    ttk.Label(right,textvariable=info,wraplength=490).pack(anchor="w",pady=6)
    preview = tk.Label(right,bg="#172736",fg="#d2edf6",text="3D プレビュー")
    preview.pack(fill="both",expand=True)
    output = tk.StringVar()
    ttk.Entry(right,width=63,textvariable=output,state="readonly").pack(fill="x",pady=6)
    def inspect(existing=False):
        from .report import Ledger
        folder = filedialog.askdirectory() if existing else output.get()
        if not folder: return
        try:
            Ledger(folder).show(root)
        except (OSError,KeyError,ValueError,RuntimeError,ImportError) as err:
            messagebox.showerror("記録の確認",f"静止画または動画の出力先を指定してください。\n{err}")
    tools = ttk.Frame(right)
    tools.pack(fill="x")
    view = ttk.Button(tools,text="今回の映像と水量を照合",command=inspect,state="disabled")
    view.pack(side="left")
    ttk.Button(tools,text="保存した記録を開く",command=lambda:inspect(True)).pack(side="right")
    actions = [trial]
    def start(mode):
        out = Path("work/Sweat")/datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        cmd = [sys.executable,"-X","utf8","-m","halo","sweat"]
        if mode==3: cmd += ["--swatch"]
        elif mode: cmd += [path.get()]
        if mode==2: cmd += ["--video"]
        scene = motion.current()==5
        total = int(duration.get())*int(fps.get()) if mode==2 and not scene else 0
        if mode in (1,2):
            if scene:
                cmd += ["--scene"]
            else:
                cmd += ["--motion",("idle","walk","run","spin","jump")[motion.current()],
                        "--seconds",duration.get(),"--fps",fps.get(),"--size",size.get()]
            if accuracy.current():
                base = {25:100,48:96,50:100}.get(int(fps.get()),120)
                if scene:
                    cmd += ["--scene-steps",str((1,3,5)[accuracy.current()])]
                else:
                    cmd += ["--hz",str(min(240,base*accuracy.current()))]
            if look.current(): cmd += ["--look",("","real","toon","clay")[look.current()]]
            if save_glands.get(): cmd += ["--save-glands"]
            if save_state.get(): cmd += ["--save-state"]
            if wetmap.get(): cmd += ["--wetmap"]
            cmd += ["--wetting",("live","bake","legacy")[wetting.current()]]
            if wet_cache.get(): cmd += ["--wet-cache"]
        if mode==2 and not scene and effect.current():
            cmd += ["--cue",("","rise","fade","beat")[effect.current()]]
        if mode in (1,2) and icon.get() and not only.get(): cmd += ["--symbol"]
        try:
            if mode in (1,2):
                chest = Chest(**{key:v.get() for key,v in chest_values.items()})
                for key,v in vars(chest).items(): cmd += ["--chest-"+key,str(v)]
                if change_level.get() and not pool_on.get():
                    raise ValueError("水位変化を使う場合はプールをオンにしてください")
                values = {key:v.get() for key,v in water_values.items()
                          if (key!="pool" or pool_on.get()) and (key!="pool_end" or change_level.get())}
                source = Water(**values,water_only=stop_sweat.get())
                if source.enabled:
                    for key,value in values.items():
                        cmd += ["--"+key.replace("_","-"),str(value)]
                    if source.water_only: cmd.append("--water-only")
                if tear_mode.current() or only.get():
                    if only.get() and site.current():
                        raise ValueError("涙だけを表示するときは滴下位置を「なし」にしてください")
                    cmd += ["--tears",MODES[tear_mode.current()] if tear_mode.current() else "single"]
                    if only.get(): cmd += ["--tears-only"]
                    if not scene: cmd += ["--tear-expression",("neutral","sad","joy")[mood.current()]]
                    for key,x in tear_values.items():
                        if not (scene and key=="blink"): cmd += ["--tear-"+key.replace("_","-"),str(x.get())]
                    cmd += ["--tear-ease",EASING[easing.current()],
                            "--tear-wipe-profile",("standard","measured",custom.get())[profile.current()]]
                    if not scene: cmd += ["--tear-wipe",("off","left","right")[wipe.current()]]
                if pinch.get():
                    if site.current()==0 or wetting.current()==2:
                        raise ValueError("分裂には鼻先・あご・自動のいずれかと共通の濡れが必要です")
                    cmd += ["--pinch","--neck-slow",str(breakup["slow"].get())]
                    if not satellites.get(): cmd += ["--no-satellite"]
                if skin.current(): cmd += ["--skin-measured",("","skin","skin_wet")[skin.current()]]
                cmd += ["--wet-device",("auto","cpu","gpu")[device.current()]]
                cmd += ["--drip",("off","auto","nose","chin")[site.current()],
                        "--floor",("off","tile","wood","fabric")[ground.current()]]
                if not scene: cmd += ["--shot",("face","follow","floor")[shot.current()]]
                for key,v in drip_values.items():
                    if not (scene and key=="bow"): cmd.extend(["--"+key,str(v.get())])
            for key,v in fields.items(): cmd.extend(["--"+key,str(v.get())])
            for key,v in areas.items():
                if v.get()!=1.: cmd.extend(["--region",f"{key}={v.get()}"])
        except ValueError as e:
            return messagebox.showerror("入力",str(e))
        except tk.TclError:
            return messagebox.showerror("入力","数値を確認してください")
        cmd.extend(["--out",str(out)])
        log = tempfile.TemporaryFile()
        proc = subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,
                                 creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        info.set("計算中…")
        progress.configure(maximum=max(1,total),value=0)
        view.state(["disabled"])
        output.set(str(out.resolve()))
        for button in actions: button.state(["disabled"])
        def poll():
            if proc.poll() is None:
                csv = out/"surface.csv"
                if csv.is_file():
                    try:
                        with csv.open("rb") as file:
                            count = max(0,sum(1 for _ in file)-1)
                        if count:
                            progress.configure(value=count if total else 0)
                            info.set(f"描画中　{count} / {total} コマ" if total else f"描画中　{count} コマ")
                    except OSError:
                        pass
                return root.after(750,poll)
            for button in actions: button.state(["!disabled"])
            log.seek(0)
            text = log.read().decode("utf8","replace")
            log.close()
            if proc.returncode:
                info.set("設定を確認してください")
                return messagebox.showerror("発汗",text[-800:])
            progress.configure(value=max(1,total))
            data = json.loads((out/"summary.json").read_text("utf8"))
            if mode==3:
                row = data["final"]
                info.set("8秒後   内側 {:.3f} mg   外側 {:.3f} mg\n保存先の swatch.png で拡大できます".format(
                         row["inner_mg"],row["outer_mg"]))
                with Image.open(out/"swatch.png") as im:
                    im.thumbnail((480,480))
                    preview.photo = ImageTk.PhotoImage(im)
                preview.configure(image=preview.photo)
                return
            info.set("分泌 {:.2f} g　演出 {:.2f} g　蒸発 {:.2f} g\n熱計算　肌 {:.2f} g　布 {:.2f} g　流下 {:.2f} g".format(
                *(data[k+"_g"] for k in ("thermal","directed","evaporated","skin","fabric","runoff"))))
            if mode:
                row = data["final_frame"]
                view.state(["!disabled"])
                info.set(info.get()+f"\n描画　髪 {row['locks_g']:.3f} g　布 {row['inner_g']+row['outer_g']:.3f} g")
                if "chest_closed" in row:
                    info.set(info.get()+f"\n胸部　保持 {row['chest_held_mg']:.2f} mg　解放 {row['chest_released_mg']:.2f} mg")
                if "water_error_g" in row:
                    info.set(info.get()+f"\n雨 {row['rain_g']:.2f} g　シャワー {row['shower_g']:.2f} g"
                             +f"　浸水 {row['immersion_g']:.2f} g")
                if "tear_left_drops" in row:
                    info.set(info.get()+f"\n涙　左 {row['tear_left_drops']}滴　右 {row['tear_right_drops']}滴"
                             +f"　手へ {float(row['tear_wipe_mg']):.2f} mg")
                if "satellites" in row:
                    info.set(info.get()+f"　衛星滴 {row['satellites']}個")
                if "floor_hits" in row:
                    info.set(info.get()+f"\n着水 {row['floor_hits']} 回　床へ {row['floor_g']:.4f} g")
                info.set(info.get()+f"\n活動腺 {row['active']:,}　流体 {row['free_drops']}滴"
                         +f"　付着 肌 {row['skin_links']}・束 {row['hair_links']}")
            output.set(str(out.resolve()))
            if mode:
                with Image.open(out/(f"frame_{data['frames']//2}.png" if data["frames"]>1 else "preview.png")) as im:
                    im.thumbnail((480,480))
                    preview.photo = ImageTk.PhotoImage(im)
                preview.configure(image=preview.photo)
            else: preview.configure(image="",text="計算完了　regions.csv に17部位を保存しました")
        poll()
    for mode,label in enumerate(["計算のみ","静止画","動画"]):
        button = ttk.Button(left,text=label,command=lambda i=mode:start(i))
        button.grid(row=16,column=mode,sticky="ew",pady=6)
        actions.append(button)
    if water_start:
        preset.current(1)
        select()
        tabs.select(water_tab)
        water_demo("rain")
    if tear_start:
        tabs.select(tear_tab)
        tear_demo()
    if check:
        root.withdraw()
        root.update_idletasks()
        root.destroy()
    else:
        root.mainloop()
