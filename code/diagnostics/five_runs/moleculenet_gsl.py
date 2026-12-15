"""Use the upstream GSL-MPP architecture with isolated 96-reference-plus-query inference."""
import argparse
from contextlib import redirect_stdout
from pathlib import Path
import os
import sys
import random
import subprocess

import numpy as np
from rdkit import Chem, RDLogger
import torch
import torch.nn.functional as F
from torch_geometric.data import Batch, Data

from moleculenet_common import data,metric,save
from moleculenet_prepare import SEEDS
from activity_gsl import SingleQueryGSL, fingerprints, similarity
from original_gsl import COMMIT, example_config, scheduler


class AtomDegree:
    # Upstream allocates exactly six degree bins. Rare hypervalent atoms retain
    # their full graph and element, with the sixth bin meaning degree >=5.
    def __init__(self,atom): self.atom=atom
    def __getattr__(self,key): return getattr(self.atom,key)
    def GetDegree(self): return min(5,self.atom.GetDegree())


def atoms(smiles):
    from TrainingFramework.ChemUtils import GetAtomFeatures,GetBondFeatures,GetEdgeList
    m=Chem.MolFromSmiles(smiles)
    x=np.asarray([GetAtomFeatures(AtomDegree(a)) for a in m.GetAtoms()])
    b=np.asarray([GetBondFeatures(a) for a in m.GetBonds()]).reshape(-1,10)
    edges=np.asarray(GetEdgeList(m),dtype="int64").reshape(-1,2)
    # All labels stay outside the PyG graphs, including for queries.
    return Data(x=torch.as_tensor(x,dtype=torch.float32),
                edge_index=torch.from_numpy(edges.T.copy()),edge_attr=torch.as_tensor(b,dtype=torch.float32))


def heads(model):
    return [model.relation_net] if model.task_num==1 else list(model.relation_nets)


def outputs(raw,reg,k):
    if reg: return raw.reshape(-1,1)
    logits=raw.reshape(-1,k,2)
    return 1/(1+np.exp((logits[:,:,0]-logits[:,:,1]).clip(-80,80)))


def fit_one(trainer,train_graphs,y,fp,threshold,validation,val_y,seed,k,reg,device,groupsize):
    net=trainer.net
    generator=np.random.default_rng(seed)
    n=len(y)
    w=[]
    if not reg:
        for col in y.T:
            counts=np.bincount(col[np.isfinite(col)].astype(int),minlength=2).clip(min=1)
            w.append(torch.tensor(counts.sum()/counts,dtype=torch.float32,device=device))
    labels=torch.as_tensor(y,dtype=torch.float32,device=device)
    # Single-task panels fit the full T graph. On Tox21, 12 full 6258 x 6258
    # graphs exceed local memory. Traverse all T in shuffled 200-node blocks.
    if n<=groupsize:
        adj=torch.from_numpy(similarity(fp,fp,threshold)).to(device)
        adj/=adj.sum(-1,keepdim=True).clamp_min(1e-12)
        full_batch=Batch.from_data_list(train_graphs).to(device)
    best,best_epoch,state=float("inf"),0,None
    for epoch in range(1,101):
        net.train()
        order=np.arange(n) if n<=groupsize else generator.permutation(n)
        for start in range(0,n,groupsize):
            ix=order[start:start+groupsize]
            if n<=groupsize:
                batch=full_batch
            else:
                batch=Batch.from_data_list([train_graphs[i] for i in ix]).to(device)
                subset=[fp[i] for i in ix]
                adj=torch.from_numpy(similarity(subset,subset,threshold)).to(device)
                adj/=adj.sum(-1,keepdim=True).clamp_min(1e-12)
            for head in heads(net):
                head.init_adj=adj
            pred,edges,_=net(batch)
            target=labels[ix]
            if reg:
                primary=F.mse_loss(pred,target)
                known_diff=torch.abs(target-target.T)>.01
                aux=edges[known_diff].square().mean()
            else:
                primary,aux=0.,0.
                pred=pred.reshape(len(ix),k,2)
                for j,relation in enumerate([edges] if k==1 else edges):
                    valid=target[:,j].isfinite()
                    if not valid.any(): continue
                    cls=target[valid,j].long()
                    primary=primary+F.cross_entropy(pred[valid,j],cls,weight=w[j])
                    # Both endpoints must have an observed label for this task.
                    same=(cls[:,None]==cls[None,:]).float()
                    same/=same.sum(-1,keepdim=True)
                    aux=aux+F.mse_loss(relation[valid][:,valid],same)
            o=trainer.opt.args
            loss=primary
            if o.get("adj_loss"):
                weight=o.get("adj_loss_weight",.1)
                loss=(1-weight)*primary+weight*o.get("adj_loss_scale",1)*aux
            trainer.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            trainer.optimizer.step()
        trainer.lr_sch.step()
        raw=validation.predict(net,chunk=16)
        if epoch==1:
            # Check the batched adaptation against upstream's standard rank-2 graph.
            original=[h.init_adj for h in heads(net)]
            try:
                for h in heads(net): h.init_adj=validation.adjacencies[0]
                native=Batch.from_data_list(validation.batch.to_data_list()[:validation.refcount+1]).to(device)
                with torch.inference_mode(): row=net(native)[0][-1].cpu().numpy()
                np.testing.assert_allclose(raw[0],row,atol=2e-4,rtol=1e-5)
            finally:
                for h,a in zip(heads(net),original): h.init_adj=a
        score=metric(val_y,outputs(raw,reg,k),reg)
        crit=score if reg else -score
        if crit<best:
            best,best_epoch=crit,epoch
            state={a:b.detach().cpu().clone() for a,b in net.state_dict().items()}
        if epoch-best_epoch>=15: break
    assert state is not None
    return {"state":state,"epoch":best_epoch,"validation_score":float(-best if not reg else best)}


def run(task,source,device,fit_seeds,fit_only):
    from TrainingFramework.ProcessControllers import Configs, RelationTrainer
    folder,ep,dev,q,bank=data(task)
    reg=task=="ESOL"
    k=len(ep)
    train,val=dev[dev.split.eq("T")],dev[dev.split.eq("V")]
    ck=folder/"checkpoints"/"gsl"
    ck.mkdir(parents=True,exist_ok=True)
    cfg=dict(example_config(source),ExpName=task,TaskNum=k,ClassNum=1 if reg else 2,
             OutputSize=k if reg else 2*k,MainMetric="RMSE" if reg else "AUC",
             CUDA_VISIBLE_DEVICES="0",label_epsilon=.01,TrialPath=str(ck.resolve())+os.sep,
             ExpDir=str(ck.resolve())+os.sep)
    cfg["DropRate"]=float(cfg["DropRate"])
    assert cfg["init_adj_norm"] and cfg["radius"]==2 and cfg["nBits"]==1024
    threshold=cfg["init_adj_epsilon"]
    # FpSimNet loads its initial graph at construction. The appropriate T-only
    # graph is then assigned before every forward; this placeholder has no labels.
    if not (ck/"init_adj.pt").is_file():
        torch.save(torch.eye(1,device=device),ck/"init_adj.pt")
    smiles=train.smiles.tolist()
    train_graphs=[atoms(s) for s in smiles]
    vsmiles=[*train.loc[bank].smiles,*val.smiles]
    vg=[atoms(s) for s in vsmiles]
    v=SingleQueryGSL(vg,vsmiles,len(bank),threshold,device)
    fp=fingerprints(smiles)
    for seed in fit_seeds:
        if (ck/f"{seed}.pt").exists(): continue
        torch.manual_seed(seed)
        random.seed(seed)
        np.random.seed(seed)
        with open(os.devnull,"w") as sink,redirect_stdout(sink):
            trainer=RelationTrainer.__new__(RelationTrainer)
            trainer.opt=Configs(dict(cfg,TorchSeed=seed))
            trainer.device,trainer.smiles_list,trainer.log_loss=device,smiles,False
            trainer.net=trainer.BuildModel()
            trainer.BuildOptimizer()
            trainer.lr_sch=scheduler(trainer)
            state=fit_one(trainer,train_graphs,train[ep].to_numpy(),fp,threshold,v,val[ep].to_numpy(),
                          seed,k,reg,device,200 if task=="Tox21" else len(train))
        torch.save(state,ck/f"{seed}.tmp")
        (ck/f"{seed}.tmp").replace(ck/f"{seed}.pt")
        print(task,"GSL-MPP frozen",seed,state["epoch"],flush=True)
    if fit_only:
        return
    if not all((ck/f"{s}.pt").is_file() for s in SEEDS):
        raise ValueError("All five validation-selected checkpoints are required for blind prediction")
    tsmiles=[*train.loc[bank].smiles,*q.smiles]
    test=SingleQueryGSL([atoms(s) for s in tsmiles],tsmiles,len(bank),threshold,device)
    with open(os.devnull,"w") as sink,redirect_stdout(sink):
        trainer=RelationTrainer.__new__(RelationTrainer)
        trainer.opt=Configs(dict(cfg,TorchSeed=11))
        trainer.device,trainer.smiles_list=device,smiles
        net=trainer.BuildModel()
    for seed in SEEDS:
        state=torch.load(ck/f"{seed}.pt",weights_only=True)
        net.load_state_dict(state["state"])
        a=outputs(test.predict(net,chunk=16),reg,k)
        save(folder,"GSL-MPP",seed,q.index,ep,a,state["epoch"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--tasks",nargs="+",required=True)
    p.add_argument("--upstream",type=Path,required=True)
    p.add_argument("--device",default="cuda")
    p.add_argument("--fit-seeds",type=int,nargs="+",default=SEEDS,choices=SEEDS)
    p.add_argument("--fit-only",action="store_true",help="Only fit the assigned seeds; never read test structures into a model.")
    args=p.parse_args()
    source=args.upstream.resolve()
    assert subprocess.check_output(["git","-C",str(source),"rev-parse","HEAD"],text=True).strip()==COMMIT
    subprocess.run(["git","-C",str(source),"diff","--quiet","HEAD","--","Models","TrainingFramework","example.py"],check=True)
    sys.path.insert(0,str(source))
    RDLogger.DisableLog("rdApp.*")
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic=True
    for task in args.tasks:
        run(task,source,torch.device(args.device),args.fit_seeds,args.fit_only)
