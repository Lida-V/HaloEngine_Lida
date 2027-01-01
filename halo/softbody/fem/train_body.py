"""制作時の人物FEMを教師とするMeshGraphNet。学習用依存は学習・推論時だけ読み込む。"""
import argparse
import json
from time import perf_counter
from itertools import permutations
from pathlib import Path

import numpy as np
from scipy.sparse import save_npz, load_npz
from .body import mounted


PROJECTS = Path(__file__).resolve().parents[3]/"projects"


def source_key(who,source):
    """同名の人物作品があるときは、共通素体だけの別作品との取り違えを止める。"""
    if not isinstance(who,str) or not who.strip():
        raise ValueError("人物の識別名を指定してください")
    if Path(who).name!=who or who in (".",".."):
        raise ValueError("人物の識別名はフォルダ名だけで指定してください")
    expected = PROJECTS/who
    if (expected/"project.json").is_file():
        if source is None or Path(source).resolve()!=expected.resolve():
            raise ValueError(f"{who} の原本と異なります。character.from で {who} を参照するか、試験体には別名を付けてください")
        return who
    return ""


def verify_source(path,who,report):
    saved = report.get("source_project")
    source = PROJECTS/saved if saved else None
    # 旧収録のうち呼び出し側の作品も残っている場合、人物の参照を照合する。
    project = path/"project.json"
    if project.is_file():
        actor = json.loads(project.read_text("utf-8-sig")).get("character",{})
        source = PROJECTS/actor["from"] if "from" in actor else path
    return source_key(who,source)


def loads(tissue,links,force,f):
    load = np.zeros_like(force)
    for link in links:
        normal = link.series*np.clip(-link.gap,0,link.limit)
        reaction = normal[:,None]*link.n
        load -= link.WT@np.einsum("ijk,ij->ik",link.R,link.MT@reaction)
    return np.column_stack((force,tissue.drive(f),load))


class Recorder:
    """入力は静止形状、材質、筋駆動、慣性、未変形時の布の法線荷重。過去の正解を参照しない。"""
    def __init__(self):
        self.rows = []

    def __call__(self,tissue,transfer,links,force,u,f,start):
        if tissue is None or (start and self.rows):
            raise ValueError("tissueを指定した1カットずつ収録してください")
        self.tissue,self.W = tissue,transfer
        self.rows.append(np.column_stack((loads(tissue,links,force,f),u)))

    def save(self,out,who,motion,fps):
        tissue = self.tissue
        s = tissue.solid
        save_npz(out/"transfer.npz",self.W)
        np.savez_compressed(out/"data.npz",x=s.rest,t=s.tets,mass=s.mass,fixed=tissue.fixed,
                            tag=tissue.tag,region=tissue.region,young=tissue.young,
                            rows=np.array(self.rows),motion=motion,who=who,fps=fps)


def record(project,body,out,who=None,model=None,device="auto"):
    from ... import spec
    from ...stage import Stage
    from ...film.output_match import Frames, write_glb, compare_glb, PASS
    from ..studio import read
    scene = spec.normalize(read(project/"project.json"))
    if model is None:
        source = source_key(who,scene["character"].get("from",project))
    clip = scene["movie"]
    if len(clip["shots"])!=1:
        raise ValueError("学習用の作品は1カットで指定してください")
    stage = Stage(scene,project,plan_only=True)
    plan = stage.plan(clip["shots"],clip["fps"],clip["size"])
    predict = Predictor(model,clip["fps"],device) if model is not None else None
    capture = None if predict else Recorder()
    out.mkdir(parents=True,exist_ok=False)
    with mounted(stage,plan,read(body),capture=capture,predict=predict) as (a,report):
        fs = Frames(stage,a)
        target = out/"actor.glb"
        write_glb(fs,target)
        result,_ = compare_glb(fs,target)
        if result["result"]!=PASS:
            raise ValueError("GLBの再生結果が一致しません")
        report.update(replay_mm=result["max"]["surface"]["mm"],motion_ok=bool(plan.report["ok"]))
        if capture is not None:
            report["source_project"] = source
            capture.save(out,who,clip["shots"][0]["motion"]["type"],clip["fps"])
        else:
            np.save(out/"predicted_mm.npy",np.array(predict.results))
            report["predict_ms"] = dict(first=predict.duration[0],
                median=float(np.median(predict.duration[1:])),p95=float(np.percentile(predict.duration[1:],95)))
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False),"utf8")
    return report


def graph(d):
    x,t,mass = (d[k] for k in ("x","t","mass"))
    edges = np.unique(np.vstack([t[:,[i,j]] for i,j in permutations(range(4),2)]),axis=0)
    delta = (x[edges[:,1]]-x[edges[:,0]])/.05
    attr = np.column_stack((delta,np.linalg.norm(delta,axis=1)))
    def average(values):
        return np.bincount(t.ravel(),np.repeat(values,4))/np.bincount(t.ravel())
    static = np.column_stack([d["fixed"],mass*10,average(d["young"])/30000,
                              *[average(d["tag"]==i) for i in range(4)]])
    return static,edges,attr


def inputs(static,mass,rows):
    # 質量で割って加速度に変換。カット先頭の過去の荷重はゼロ。
    force = rows[:,:,:9]/mass[None,:,None]
    scaled = np.arcsinh(force/4)
    history = [scaled]
    for k in (1,2):
        history.append(np.pad(scaled,((k,0),(0,0),(0,0)))[:len(force)])
    inputs = np.concatenate([np.broadcast_to(static,(len(rows),*static.shape)),
                             *history],axis=2)
    return inputs


class Predictor:
    def __init__(self,path,fps,device):
        import torch
        from .learn import network
        if device=="auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        torch.set_num_threads(1)
        data = torch.load(path,weights_only=True,map_location=device)
        if fps!=data["fps"]:
            raise ValueError("学習時のfpsと異なります")
        self.net = network(data["kwargs"],device,"torch")
        self.net.load_state_dict(data["state"])
        self.net.eval()
        self.results = []
        self.duration = []

    def __call__(self,tissue,transfer,links,force,f,start):
        begin = perf_counter()
        import torch
        from torch_geometric.data import Data
        if tissue is None:
            raise ValueError("予測にはtissueが必要です")
        s = tissue.solid
        if start:
            self.static,index,attr = graph(dict(x=s.rest,t=s.tets,mass=s.mass,fixed=tissue.fixed,
                                                young=tissue.young,tag=tissue.tag))
            self.edges = Data(edge_index=torch.tensor(index.T.copy(),dtype=torch.long,device=self.device),
                              num_nodes=len(s.mass))
            self.attr = torch.tensor(attr,dtype=torch.float32,device=self.device)
            self.history = [np.zeros((len(s.mass),9),np.float32)]*2
            self.features = np.zeros((len(s.mass),self.static.shape[1]+27),np.float32)
            self.features[:,:-27] = self.static
            self.x = torch.empty(self.features.shape,dtype=torch.float32,device=self.device)
        current = np.arcsinh(loads(tissue,links,force,f)/s.mass[:,None]/4).astype(np.float32)
        self.features[:,-27:-18] = current
        self.features[:,-18:-9],self.features[:,-9:] = self.history
        self.history = [current,self.history[0]]
        with torch.inference_mode():
            self.x.copy_(torch.from_numpy(self.features))
            pred = self.net(self.x,self.attr,self.edges).cpu().numpy()
        pred[tissue.fixed] = 0.
        self.results.append(pred)
        self.duration.append((perf_counter()-begin)*1000)
        return pred.astype(float)*.001


class Clip:
    def __init__(self,path,device):
        import torch
        self.path = path
        with np.load(path/"data.npz",allow_pickle=False) as d:
            self.identity = str(d["who"]),str(d["motion"])
            file = path/"report.json"
            self.source = verify_source(path,self.identity[0],json.loads(file.read_text("utf8")) if file.is_file() else {})
            self.fps = int(d["fps"])
            static,index,attr = graph(d)
            nodes = inputs(static,d["mass"],d["rows"])
            self.y = torch.tensor(d["rows"][:,:,9:]*1000,dtype=torch.float32,device=device)
        self.x = torch.tensor(nodes,dtype=torch.float32,device=device)
        self.edge = torch.tensor(index.T.copy(),dtype=torch.long,device=device)
        self.attr = torch.tensor(attr,dtype=torch.float32,device=device)
        self.cache = {}

    def forward(self,net,ids):
        import torch
        from torch_geometric.data import Data
        x = self.x[ids]
        k,n,w = x.shape
        if k not in self.cache:
            index = (self.edge[:,None,:]+torch.arange(k,device=x.device)[None,:,None]*n).reshape(2,-1)
            self.cache[k] = self.attr.repeat(k,1),Data(edge_index=index,num_nodes=k*n)
        attr,graph = self.cache[k]
        pred = net(x.reshape(-1,w),attr,graph).reshape(k,n,3)
        return pred*(1-x[:,:,:1])


def measure(net,clip,out):
    import torch
    with torch.no_grad():
        pred = torch.cat([clip.forward(net,slice(i,i+4)) for i in range(0,len(clip.x),4)])
        y = clip.y.cpu().numpy()
        pred = pred.cpu().numpy()
    if not np.isfinite(pred).all():
        raise ValueError("推定変位が不正です")
    np.save(out,pred)
    W = load_npz(clip.path/"transfer.npz")
    def surface(z):
        return (W@z.transpose(1,0,2).reshape(W.shape[1],-1)).reshape(W.shape[0],-1,3)
    err = surface(pred-y)
    def rms(a):
        return float(np.sqrt(np.mean(a*a)))
    return dict(actor=clip.identity[0],motion=clip.identity[1],frames=len(y),nodes=y.shape[1],
                node_rmse_mm=rms(pred-y),skin_rmse_mm=rms(err),skin_zero_mm=rms(surface(y)),
                skin_max_distance_mm=float(np.linalg.norm(err,axis=2).max()))


def check_clips(paths,allow_warnings=False):
    flagged = []
    for path in paths:
        file = path/"report.json"
        if not file.is_file() or json.loads(file.read_text("utf8")).get("motion_ok") is not True:
            flagged.append(str(path))
    if flagged and not allow_warnings:
        raise ValueError("元の動作が未検査または警告あり。カットを確認してください "+", ".join(flagged))
    return flagged


def fit(train,test,out,device="auto",steps=850,allow_warnings=False):
    flagged = check_clips([*train,*test],allow_warnings)
    import torch
    from importlib.metadata import version
    from .learn import network
    if not train or not test or not 1<=steps<=20000:
        raise ValueError("学習カット、評価カットと反復回数を確認してください")
    if device=="auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(123)
    torch.set_num_threads(1)
    learn = [Clip(p,device) for p in train]
    hold = [Clip(p,device) for p in test]
    if {c.identity for c in learn}&{c.identity for c in hold}:
        raise ValueError("同じ人物の同じ動作を学習と評価に使えません")
    if len({c.fps for c in learn+hold})!=1:
        raise ValueError("時間間隔の異なるカットです")
    kwargs = dict(input_dim_nodes=learn[0].x.shape[2],input_dim_edges=4,output_dim=3,
                  processor_size=3,hidden_dim_processor=48,hidden_dim_edge_encoder=48,
                  hidden_dim_node_encoder=48,hidden_dim_node_decoder=48)
    model = network(kwargs,device,"torch")
    optim = torch.optim.AdamW(model.parameters(),lr=.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim,steps,eta_min=.00003)
    out.mkdir(parents=True,exist_ok=False)
    model.train()
    for i in range(steps):
        clip = learn[i%len(learn)]
        ids = torch.randint(len(clip.x),(4,),device=device)
        optim.zero_grad(set_to_none=True)
        loss = (clip.forward(model,ids)-clip.y[ids]).square().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        optim.step()
        scheduler.step()
        if i%100==0:
            print(i,float(loss.detach()),flush=True)
    sources = {c.identity[0]:c.source for c in learn if c.source}
    torch.save(dict(kwargs=kwargs,state=model.state_dict(),fps=learn[0].fps,sources=sources),out/"body.pt")
    data = torch.load(out/"body.pt",weights_only=True,map_location=device)
    replay = network(data["kwargs"],device,"torch")
    replay.load_state_dict(data["state"])
    replay.eval()
    results = [measure(replay,c,out/f"prediction_{i}.npy") for i,c in enumerate(hold)]
    report = dict(physicsnemo=version("nvidia-physicsnemo"),steps=steps,motion_warnings=flagged,sources=sources,
                  device=torch.cuda.get_device_name() if device=="cuda" else device,
                  train=[(*c.identity,len(c.x)) for c in learn],evaluation=results)
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False),"utf8")
    return report


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode",required=True)
    p = sub.add_parser("record")
    p.add_argument("project",type=Path)
    p.add_argument("body",type=Path)
    p.add_argument("--who",required=True)
    p.add_argument("--out",type=Path,required=True)
    p = sub.add_parser("predict")
    p.add_argument("project",type=Path)
    p.add_argument("body",type=Path)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--device",choices=["auto","cuda","cpu"],default="auto")
    p.add_argument("--out",type=Path,required=True)
    p = sub.add_parser("fit")
    p.add_argument("--train",nargs="+",type=Path,required=True)
    p.add_argument("--test",nargs="+",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--device",choices=["auto","cuda","cpu"],default="auto")
    p.add_argument("--steps",type=int,default=850)
    p.add_argument("--allow-warnings",action="store_true",help="元動作の未検査・警告を許可し、結果に記録する")
    args = vars(parser.parse_args())
    op = args.pop("mode")
    print(json.dumps((fit if op=="fit" else record)(**args),allow_nan=False))
