"""Five repetitions of sparse reference graphs on ESOL, BBBP and the 12 Tox21 endpoints."""
import argparse
from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
from rdkit import DataStructs, RDLogger
import torch
from torch import nn
import torch.nn.functional as F

from moleculenet_common import data, metric, save
from moleculenet_prepare import SEEDS
from activity_graph import LocalEvaluation
from chem_edges import ChemicalEdges, EDGE_SIZES
from encoder import encode_structures
from episodes import Episode
from model import RelationRegressor

ARMS={"A":"scalar","B":"ecfp_delta","C":"ecfp_mmp"}


class Inputs:
    def __init__(self, smiles, folder, weights, fragments):
        self.chem=ChemicalEdges(smiles,folder/"cache",fragments)
        self.emb=encode_structures(smiles,weights,folder/"cache")

    def neighbors(self,refs,queries):
        # Bulk Tanimoto evaluates only the current reference bank. The stable sort
        # in canonical ID order reproduces ChemicalEdges.neighbors tie-breaking.
        assert list(refs)==sorted(refs)
        chem=self.chem
        all_ids=list(refs)+list(queries)
        row=np.asarray([chem._positions[i] for i in all_ids])
        fps=[chem._fingerprints[i] for i in row[:len(refs)]]
        scores=np.asarray([DataStructs.BulkTanimotoSimilarity(chem._fingerprints[i],fps) for i in row])
        np.fill_diagonal(scores[:len(refs)],0)
        ranks=np.argsort(-scores,axis=1,kind="stable")[:,:10]
        best=np.take_along_axis(scores,ranks,axis=1)
        return all_ids,row,ranks,best

    def graph(self,refs,queries,z,arm):
        ids,row,ranks,best=self.neighbors(refs,queries)
        # The self loop is first in each receiving row. Masked query labels (all
        # endpoints) are zero on input even when they are known for supervised loss.
        n=len(ids)
        nodes=np.arange(n)
        source=np.column_stack((nodes,ranks)).ravel()
        destination=np.repeat(nodes,ranks.shape[1]+1)
        weights=np.column_stack((np.ones(n),best)).astype("float32").ravel()
        take=weights>0
        source,destination,weights=source[take],destination[take],weights[take]
        weights/=np.bincount(destination,weights=weights,minlength=n).astype("float32")[destination]
        targets=np.stack([z[i] for i in refs]).astype("float32")
        values=np.zeros((n,2*targets.shape[1]),dtype="float32")
        values[:len(refs),:targets.shape[1]]=np.nan_to_num(targets)
        values[:len(refs),targets.shape[1]:]=np.isfinite(targets)
        x=np.concatenate((np.stack([self.emb[i] for i in ids]),values),axis=1)
        feat=np.zeros((len(source),EDGE_SIZES[arm]),dtype="float32")
        if arm!="scalar":
            feat[:,:1024]=self.chem._bits[row[destination]]-self.chem._bits[row[source]]
        if arm=="ecfp_mmp":
            # Reuse the project's ordered old/new fragments and bit encoding word-for-word.
            for j,(a,b) in enumerate(zip(source,destination)):
                if a!=b and self.chem.transformation(ids[a],ids[b]) is not None:
                    feat[j,1024:]=self.chem.features(ids[a],ids[b],arm)[1024:]
        assert (values[len(refs):]==0).all()
        return Episode(tuple(ids),torch.from_numpy(x),torch.tensor(np.stack((source,destination))),
                       torch.from_numpy(feat),torch.from_numpy(weights),torch.arange(len(refs),n))


def net(arm,k,seed,device):
    torch.manual_seed(seed)
    model=RelationRegressor(300+2*(k-1),use_mmp=arm=="ecfp_mmp")
    if k>1:
        model.predict=nn.Linear(model.predict.in_features,k)
    return model.to(device)


def fit(method,seed,folder,endpoints,train,val,anchors,inputs,device,reg):
    arm=ARMS[method]
    ids=train.index.to_numpy()
    k=len(endpoints)
    y=train[endpoints].to_numpy()
    mean=np.nanmean(y,axis=0) if reg else np.zeros(k)
    std=np.nanstd(y,axis=0).clip(min=1e-8) if reg else np.ones(k)
    z=dict(zip(ids,(y-mean)/std))
    graph=inputs.graph(anchors,val.index,z,arm)
    ev=LocalEvaluation(graph,device)
    model=net(arm,k,seed,device)
    opt=torch.optim.Adam(model.parameters(),lr=.001)
    rng,rr=np.random.default_rng(seed),np.random.default_rng(12026)
    best,best_epoch,state=float("inf"),0,None
    with torch.no_grad():
        # Reference calculation uses independent induced two-hop graphs.
        from episodes import two_hop_query
        model.eval()
        got=ev.values(model).reshape(-1,k)[:1]
        local=two_hop_query(graph,int(graph.query_rows[0])).to(device)
        expect=model(local)[local.query_rows].cpu().numpy().reshape(-1,k)
        np.testing.assert_allclose(got,expect,atol=2e-5,rtol=1e-5)
    for epoch in range(1,101):
        hidden=set(rng.choice(ids,size=max(1,round(.2*len(ids))),replace=False))
        q=[i for i in ids if i in hidden]
        pool=[i for i in ids if i not in hidden]
        refs=sorted(rr.choice(pool,min(96,len(pool)),replace=False))
        g=inputs.graph(refs,q,z,arm).to(device)
        model.train()
        output=model(g)[g.query_rows].reshape(-1,k)
        target=torch.tensor(np.stack([z[i] for i in q]),dtype=output.dtype,device=device)
        ok=target.isfinite()
        loss=F.mse_loss(output[ok],target[ok]) if reg else F.binary_cross_entropy_with_logits(output[ok],target[ok])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        p=ev.values(model).reshape(-1,k)*std+mean
        score=metric(val[endpoints].to_numpy(),p,reg)
        criterion=score if reg else -score
        if criterion<best:
            best,best_epoch,state=criterion,epoch,deepcopy(model.state_dict())
        if epoch-best_epoch>=15:
            break
    assert state is not None
    return dict(state={a:b.cpu() for a,b in state.items()},epoch=best_epoch,best=best)


def run(task,methods,weights,device):
    folder,endpoints,dev,q,anchors=data(task)
    reg=task=="ESOL"
    train,val=dev[dev.split.eq("T")],dev[dev.split.eq("V")]
    ck=folder/"checkpoints"
    ck.mkdir(exist_ok=True)
    # Preparation for fitting and validation sees only T/V structures and T/V labels.
    pending=[(m,s) for m in methods if m in ARMS for s in SEEDS if not (ck/f"{m}_{s}.pt").exists()]
    if pending:
        train_inputs=Inputs(dev.smiles.to_dict(),folder,weights,any(m=="C" for m,s in pending))
        for method,seed in pending:
            state=fit(method,seed,folder,endpoints,train,val,anchors,train_inputs,device,reg)
            tmp=ck/f"{method}_{seed}.tmp"
            torch.save(state,tmp)
            tmp.replace(ck/f"{method}_{seed}.pt")
            print(task,method,seed,"frozen",state["epoch"],flush=True)
        del train_inputs
    smi={**train.loc[anchors].smiles.to_dict(),**q.smiles.to_dict()}
    test_inputs=Inputs(smi,folder,weights,"C" in methods)
    yy=train[endpoints].to_numpy()
    k=len(endpoints)
    mean=np.nanmean(yy,axis=0) if reg else np.zeros(k)
    std=np.nanstd(yy,axis=0).clip(min=1e-8) if reg else np.ones(k)
    z=dict(zip(train.index,(yy-mean)/std))
    for method in methods:
        if method=="kNN":
            labels=train.loc[anchors,endpoints].to_numpy()
            for seed in SEEDS:
                _,_,neighbors,similarity=test_inputs.neighbors(anchors,q.index)
                v=labels[neighbors[len(anchors):]]
                w=similarity[len(anchors):,:,None]*np.isfinite(v)
                sums=w.sum(axis=1)
                fallback=np.broadcast_to(np.nanmean(labels,axis=0),sums.shape).copy()
                results=np.divide((np.nan_to_num(v)*w).sum(axis=1),sums,out=fallback,where=sums>0)
                save(folder,method,seed,q.index,endpoints,results,0)
            continue
        ev=LocalEvaluation(test_inputs.graph(anchors,q.index,z,ARMS[method]),device)
        for seed in SEEDS:
            state=torch.load(ck/f"{method}_{seed}.pt",weights_only=True)
            model=net(ARMS[method],k,seed,device)
            model.load_state_dict(state["state"])
            pred=ev.values(model).reshape(-1,k)
            pred=pred*std+mean if reg else 1/(1+np.exp(-pred.clip(-80,80)))
            save(folder,method,seed,q.index,endpoints,pred,state["epoch"])
    print(task,"blind results",methods,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--tasks",nargs="+",required=True)
    p.add_argument("--methods",nargs="+",default=["A","B","C","kNN"])
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--device",default="cpu")
    a=p.parse_args()
    RDLogger.DisableLog("rdApp.*")
    torch.set_num_threads(2)
    for task in a.tasks:
        run(task,a.methods,a.weights,a.device)
