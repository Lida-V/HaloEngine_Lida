"""PhysicsNeMo MeshGraphNet。片面を固定した弾性体の初回荷重をFEMから学習する検証用コマンド。"""
import argparse
from itertools import permutations
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .volume import build


def specimen():
    s = build(dict(block=dict(size=[.12,.12,.12],cells=[3,3,3])))
    x = s.rest
    fixed,top = x[:,2]<-.059, x[:,2]>.059
    edges = np.unique(np.vstack([s.tets[:,[i,j]] for i,j in permutations(range(4),2)]),axis=0)
    delta = (x[edges[:,1]]-x[edges[:,0]])/.04
    edge_features = np.column_stack((delta,np.linalg.norm(delta,axis=1)))
    def inputs(force):
        load = top[:,None]*force/top.sum()
        return np.column_stack((x/.06,fixed,top,load,np.tile(force/16,(len(x),1)))),load
    return s,edges,edge_features,fixed,inputs


def cases():
    """学習と検証の荷重を分離する。試験問題は静止状態から1/120秒後の変位。"""
    s,edges,edge_features,fixed,inputs = specimen()
    x = s.rest
    nodes,labels = [],[]
    train = np.random.default_rng(43).uniform([-4,-4,-16],[4,4,-1],(32,3))
    test = [[0,0,-5],[3,-2,-11],[-2,1,-8],[2,3,-14]]
    for force in np.vstack((train,test)):
        sample,load = inputs(force)
        y,_,_ = s.step(x,0*x,1/120,fixed=fixed,force=load)
        nodes.append(sample)
        labels.append((y-x)*1000)
    return np.stack(nodes),edges,edge_features,np.stack(labels),len(train)


def network(kwargs,device,backend):
    """2.1.1の均一グラフ用。集約をTorch標準演算に置換しても同じ重みを再生できる。"""
    import torch
    from physicsnemo.models.meshgraphnet import MeshGraphNet

    class Sum(torch.nn.Module):
        def __init__(self,processor):
            super().__init__()
            self.processor_layers = processor.processor_layers

        def forward(self,nodes,edges,graph):
            src,dst = graph.edge_index
            layers = self.processor_layers
            for i in range(0,len(layers),2):
                both = torch.cat((edges,nodes[src],nodes[dst]),dim=1)
                edges = edges+layers[i].edge_mlp.model(both)
                incoming = torch.zeros_like(nodes).index_add_(0,dst,edges)
                nodes = nodes+layers[i+1].node_mlp(torch.cat((incoming,nodes),dim=1))
            return nodes

    model = MeshGraphNet(**kwargs)
    if backend=="torch":
        model.processor = Sum(model.processor)
    return model.to(device)


def predict_load(path,force,device="cpu",backend="torch"):
    """同じ試験体の上面に加える合力Nから、節点ごとの変位mmを返す。"""
    from . import array
    force = array(force,(3,),"force")
    if (np.abs(force[:2])>4).any() or not -16<=force[2]<=-1:
        raise ValueError("学習範囲は横方向±4 N、鉛直方向−16〜−1 Nです")
    import torch
    from torch_geometric.data import Data
    _,edges,features,_,inputs = specimen()
    nodes,_ = inputs(force)
    data = torch.load(path,weights_only=True,map_location=device)
    model = network(data["kwargs"],device,backend)
    model.load_state_dict(data["state"])
    model.eval()
    graph = Data(edge_index=torch.as_tensor(edges.T.copy(),dtype=torch.long,device=device),num_nodes=len(nodes))
    with torch.no_grad():
        x = torch.as_tensor(nodes,dtype=torch.float32,device=device)
        e = torch.as_tensor(features,dtype=torch.float32,device=device)
        return (model(x,e,graph)*(1-x[:,3:4])).cpu().numpy()


def experiment(out,device,epochs,backend):
    from importlib.metadata import version
    import torch
    from torch_geometric.data import Data
    if not 1<=epochs<=5000:
        raise ValueError("epochsを確認してください")
    if device=="auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(43)
    torch.set_num_threads(1)
    nodes,edges,features,labels,split = cases()
    samples,n,width = nodes.shape
    def tensor(a):
        return torch.as_tensor(a,dtype=torch.float32,device=device)
    def batch(lo,hi):
        k = hi-lo
        index = (np.arange(k)[:,None,None]*n+edges).reshape(-1,2).T.copy()
        graph = Data(edge_index=torch.tensor(index,dtype=torch.long,device=device),num_nodes=n*k)
        return tensor(nodes[lo:hi].reshape(-1,width)),tensor(np.tile(features,(k,1))),graph,tensor(labels[lo:hi].reshape(-1,3))
    train,test = batch(0,split),batch(split,samples)
    kwargs = dict(input_dim_nodes=width,input_dim_edges=4,output_dim=3,processor_size=3,
                  hidden_dim_processor=48,hidden_dim_edge_encoder=48,hidden_dim_node_encoder=48,
                  hidden_dim_node_decoder=48)
    model = network(kwargs,device,backend)
    optim = torch.optim.AdamW(model.parameters(),lr=.002)
    def predict(net,b):
        return net(*b[:3])*(1-b[0][:,3:4])
    def rmse(a):
        return float(a.square().mean().sqrt().detach().cpu())
    model.train()
    start = perf_counter()
    for i in range(epochs):
        optim.zero_grad(set_to_none=True)
        loss = (predict(model,train)-train[3]).square().mean()
        loss.backward()
        optim.step()
        if i==epochs*3//4:
            optim.param_groups[0]["lr"] *= .25
    model.eval()
    with torch.no_grad():
        training = rmse(predict(model,train)-train[3])
        pred = predict(model,test)
        error = rmse(pred-test[3])
        baseline = rmse(test[3])
        peak = float(torch.linalg.vector_norm(pred-test[3],dim=1).max().cpu())
    if not np.isfinite(error+training) or error>=baseline:
        raise ValueError(f"未学習荷重で静止予測を改善できませんでした {error} / {baseline}")
    out.mkdir(parents=True,exist_ok=False)
    torch.save(dict(kwargs=kwargs,state=model.state_dict()),out/"model.pt")
    data = torch.load(out/"model.pt",weights_only=True,map_location=device)
    replay = network(data["kwargs"],device,backend)
    replay.load_state_dict(data["state"])
    replay.eval()
    with torch.no_grad():
        torch.testing.assert_close(pred,predict(replay,test),atol=1e-5,rtol=1e-4)
    np.savez_compressed(out/"cases.npz",nodes=nodes,edges=edges,features=features,
                        fem_mm=labels,split=split,predicted_mm=pred.cpu().numpy().reshape(-1,n,3))
    report = dict(physicsnemo=version("nvidia-physicsnemo"),torch=torch.__version__,aggregation=backend,
                  device=torch.cuda.get_device_name() if device=="cuda" else device,epochs=epochs,
                  train=split,test=samples-split,nodes=n,edges=len(edges),train_rmse_mm=training,
                  test_rmse_mm=error,zero_rmse_mm=baseline,peak_distance_mm=peak,
                  seconds=perf_counter()-start,task="one step, fixed geometry, new loads")
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False),"utf8")
    return report


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--out",type=Path)
    group.add_argument("--model",type=Path)
    parser.add_argument("--force",type=float,nargs=3,metavar=("FX","FY","FZ"))
    parser.add_argument("--device",choices=["auto","cuda","cpu"],default="auto")
    parser.add_argument("--epochs",type=int,default=300)
    parser.add_argument("--backend",choices=["torch","scatter"],default="torch")
    args = parser.parse_args()
    if args.model:
        if args.force is None:
            parser.error("--modelには--forceが必要です")
        import torch
        device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device=="auto" else args.device
        pred = predict_load(args.model,args.force,device,args.backend)
        print(json.dumps(dict(force_N=args.force,peak_mm=float(np.linalg.norm(pred,axis=1).max()),
                              displacement_mm=pred.tolist()),allow_nan=False))
    else:
        if args.out.exists() or args.force is not None:
            parser.error("学習時は新しい出力先を指定し、--forceを外してください")
        print(json.dumps(experiment(args.out,args.device,args.epochs,args.backend)))
