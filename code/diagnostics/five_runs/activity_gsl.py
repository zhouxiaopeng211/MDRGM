"""经过归纳评估适配的作者版GSL-MPP。梯度只在T图更新，每个未知分子单独接入96个训练参考。"""
import argparse
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import random
import subprocess
import sys

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from rdkit import DataStructs
import torch
from torch_geometric.data import Batch

from activity_graph import HERE, TASKS, SEEDS, digest, references
from original_gsl import COMMIT, example_config, scheduler


def fingerprints(smiles):
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=1024)
    return [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in smiles]


def similarity(fps, others, threshold):
    scores = np.asarray([DataStructs.BulkTanimotoSimilarity(fp,others) for fp in fps],dtype=np.float32)
    scores[scores<threshold] = 0
    return scores


class SingleQueryGSL:
    """按批并行执行多个相互独立的固定参考库+单查询图。不会创建查询间的分子对。"""
    def __init__(self, mol_graphs, smiles, n_refs, threshold, device):
        assert len(smiles)>n_refs>0 and len(mol_graphs)==len(smiles)
        self.refcount = n_refs
        self.batch = Batch.from_data_list(mol_graphs).to(device)
        fps = fingerprints(smiles)
        core = similarity(fps[:n_refs],fps[:n_refs],threshold)
        cross = similarity(fps[n_refs:],fps[:n_refs],threshold)
        adj = np.ones((len(cross),n_refs+1,n_refs+1),dtype=np.float32)
        adj[:,:-1,:-1] = core
        adj[:,-1,:-1] = adj[:,:-1,-1] = cross
        self.adjacencies = torch.from_numpy(adj).to(device)
        self.adjacencies /= self.adjacencies.sum(-1,keepdim=True).clamp_min(1e-12)

    @torch.inference_mode()
    def predict(self, model, chunk=8):
        model.eval()
        # 原子图互不相连，eval 模式下每个分子的GIN编码可复用。
        m = model.encode_projection(model.mol_encoder(self.batch))
        n = self.refcount
        nets = [model.relation_net] if model.task_num==1 else list(model.relation_nets)
        originals = [net.init_adj for net in nets]
        try:
            out = []
            for start in range(0,len(m)-n,chunk):
                q = m[n+start:n+start+chunk]
                views = torch.cat([m[:n].expand(len(q),-1,-1),q.unsqueeze(1)],1)
                predictions = []
                for net in nets:
                    net.init_adj = self.adjacencies[start:start+len(q)]
                    predictions.append(net(views)[:,-1,:])
                out.append(torch.cat(predictions,dim=-1))
            return torch.cat(out).cpu().numpy()
        finally:
            for net,adj in zip(nets,originals):
                net.init_adj = adj


def featurize(opt, smiles, values=None):
    from TrainingFramework.Featurizer import PyGGraphFeaturizer
    featurizer = PyGGraphFeaturizer(opt)
    if values is None:
        values = [float("nan")]*len(smiles)
    return [featurizer.featurize({"SMILES":s,"Value":y}) for s,y in zip(smiles,values)]


def replay_one(net,evaluation,graphs,prediction,device):
    n=evaluation.refcount
    original=net.relation_net.init_adj
    net.relation_net.init_adj=evaluation.adjacencies[0]
    batch=Batch.from_data_list(graphs[:n+1]).to(device)
    try:
        with torch.inference_mode():
            expected=net(batch)[0][-1].cpu().numpy()
        np.testing.assert_allclose(prediction[0],expected,atol=2e-4,rtol=1e-5)
    finally:
        net.relation_net.init_adj=original


def run_target(args,t,work=None):
    from TrainingFramework.ProcessControllers import Configs, RelationTrainer
    work=work if work is not None else args.root/TASKS[t]
    out=args.out/"strict_gsl"/t
    out.mkdir(parents=True,exist_ok=True)
    dev=pd.read_csv(work/"development.csv")
    train=dev[dev.split.eq("train")].set_index("id").sort_index()
    val=dev[dev.split.eq("val")].set_index("id").sort_index()
    assert dev.id.is_unique and set(train.index).isdisjoint(val.index)
    smiles=pd.read_csv(work/"structures.csv",usecols=["id","smiles"]).set_index("id").smiles
    ids=references(train)
    pd.DataFrame({"id":ids}).to_csv(out/"reference_ids.csv",index=False)
    device=torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    train_s=smiles.loc[train.index].tolist()
    val_s=smiles.loc[[*ids,*val.index]].tolist()
    cfg=dict(example_config(args.upstream),ExpName=t,TaskNum=1,ClassNum=1,OutputSize=1,MainMetric="RMSE",
             CUDA_VISIBLE_DEVICES="0",label_epsilon=0.01,TrialPath=str(out.resolve())+os.sep,
             ExpDir=str(out.resolve())+os.sep)
    cfg["DropRate"]=float(cfg["DropRate"])
    assert cfg["init_adj_norm"] and cfg["radius"]==2 and cfg["nBits"]==1024
    threshold=cfg["init_adj_epsilon"]
    fps=fingerprints(train_s)
    adj=torch.from_numpy(similarity(fps,fps,threshold)).to(device)
    adj/=adj.sum(1,keepdim=True).clamp_min(1e-12)
    torch.save(adj,out/"init_adj.pt")
    with open(os.devnull,"w") as sink,redirect_stdout(sink):
        opt=Configs(dict(cfg,TorchSeed=args.seeds[0]))
        batch=Batch.from_data_list(featurize(opt,train_s,train.pki.tolist())).to(device)
        vg=featurize(opt,val_s)
    ve=SingleQueryGSL(vg,val_s,len(ids),threshold,device)
    ix=torch.arange(len(train),device=device)
    assert batch.y.isfinite().all() and ve.batch.y.isnan().all()
    results=[]
    for seed in args.seeds:
        folder=out/"GSL-MPP"/f"s{seed}"
        folder.mkdir(parents=True,exist_ok=True)
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        with open(os.devnull,"w") as sink,redirect_stdout(sink):
            trainer=RelationTrainer.__new__(RelationTrainer)
            trainer.opt=Configs(dict(cfg,TorchSeed=seed))
            trainer.device,trainer.smiles_list,trainer.log_loss=device,train_s,False
            trainer.net=trainer.BuildModel()
            trainer.BuildOptimizer()
            trainer.BuildCriterion()
            trainer.lr_sch=scheduler(trainer)
            net=trainer.net
            if not (folder/"validation.csv").is_file():
                best,best_epoch=float("inf"),0
                history=[]
                for epoch in range(1,101):
                    net.train()
                    trainer.TrainOneEpoch(net,[batch],ix,[],[],trainer.optimizer,trainer.criterion,None)
                    raw=ve.predict(net)
                    rmse=float(np.sqrt(np.mean((raw[:,0]-val.pki.to_numpy())**2)))
                    if not np.isfinite(rmse):
                        raise ValueError("验证误差含非有限值")
                    if epoch==1:
                        replay_one(net,ve,vg,raw,device)
                    history.append({"epoch":epoch,"val_rmse":rmse})
                    if rmse<best:
                        best,best_epoch=rmse,epoch
                        val_pred=raw[:,0].copy()
                        torch.save(dict(model=net.state_dict(),seed=seed,target=t,dev_sha=digest(work/"development.csv"),
                                        epoch=epoch,validation_rmse=rmse,upstream_commit=COMMIT),folder/"best.tmp")
                        (folder/"best.tmp").replace(folder/"best.pt")
                    if epoch-best_epoch>=15:
                        break
                pd.DataFrame(history).to_csv(folder/"history.csv",index=False)
                pd.DataFrame({"id":val.index,"prediction":val_pred}).to_csv(folder/"validation.csv",index=False)
        results.append((seed,folder))
        print(t,"GSL",seed,"selected",flush=True)
    # 读到测试清单前，所有训练及验证选轮均已完成。本程序从不读 test_truth。
    test=pd.read_csv(work/"test_queries.csv",usecols=["source_row","id"])
    query_ids=sorted(test.id.unique())
    assert set(query_ids).isdisjoint(dev.id) and test.source_row.is_unique
    ts=smiles.loc[[*ids,*query_ids]].tolist()
    with open(os.devnull,"w") as sink,redirect_stdout(sink):
        tg=featurize(opt,ts)
    te=SingleQueryGSL(tg,ts,len(ids),threshold,device)
    assert te.batch.y.isnan().all()
    for seed,folder in results:
        saved=torch.load(folder/"best.pt",map_location=device,weights_only=True)
        assert saved["target"]==t and saved["seed"]==seed and saved["dev_sha"]==digest(work/"development.csv")
        net.load_state_dict(saved["model"])
        raw=te.predict(net)
        replay_one(net,te,tg,raw,device)
        values=pd.Series(raw[:,0],index=query_ids)
        frame=test.assign(prediction=test.id.map(values),target=t,arm="GSL-MPP",seed=seed)
        assert np.isfinite(frame.prediction).all()
        frame.to_csv(folder/"predictions.csv",index=False)
        receipt={k:v for k,v in saved.items() if k!="model"}
        receipt.update(train_ids=len(train),val_ids=len(val),test_rows=len(test),known_refs=len(ids),
                       checkpoint_sha256=digest(folder/"best.pt"),queries_sha256=digest(work/"test_queries.csv"))
        (folder/"receipt.json").write_text(json.dumps(receipt,indent=2),encoding="utf8")
    print(t,"GSL predictions exported",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("--upstream",required=True,type=Path)
    p.add_argument("--targets",nargs="+",choices=TASKS,default=list(TASKS))
    p.add_argument("--seeds",nargs="+",default=SEEDS,type=int)
    p.add_argument("--out",type=Path,default=HERE)
    args=p.parse_args()
    source=args.upstream.resolve()
    assert subprocess.check_output(["git","-C",str(source),"rev-parse","HEAD"],text=True).strip()==COMMIT
    subprocess.run(["git","-C",str(source),"diff","--quiet","HEAD","--","Models","TrainingFramework","example.py"],check=True)
    sys.path.insert(0,str(source))
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    for target in args.targets:
        run_target(args,target)
