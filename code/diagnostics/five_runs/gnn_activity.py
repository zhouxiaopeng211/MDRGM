"""四个活性靶点的端到端单分子基线，训练进程不读测试真值；单独运行 score 后统一揭盲。"""
import argparse
from hashlib import sha256
from pathlib import Path
from time import monotonic
from tempfile import gettempdir
import json

import numpy as np
import pandas as pd
import torch

from gnn_models import predict_gnn


HERE=Path(__file__).resolve().parent
TASKS={'CHEMBL2034_Ki':'gr-validation-neighbors','CHEMBL262_Ki':'gsk-threshold-confirm',
       'CHEMBL231_Ki':'h1-threshold-confirm','CHEMBL5023_Ki':'mtac-mdm2-benchmark'}
METHODS=('GIN','SchNet','D-MPNN')
SEEDS=(11,22,33,44,55)


def digest(work):
    h=sha256()
    for name in ['development.csv','test_queries.csv','structures.csv']:
        h.update((work/name).read_bytes())
    for name in ['gnn_models.py','gnn_activity.py']:
        h.update((HERE/name).read_bytes())
    return h.hexdigest()


def fit(args):
    for target in args.target:
        work=args.root/TASKS[target]
        key=digest(work)
        structures=pd.read_csv(work/'structures.csv').set_index('id').smiles.to_dict()
        dev=pd.read_csv(work/'development.csv')
        test=pd.read_csv(work/'test_queries.csv',usecols=['id','source_row'])
        fit_ids=dev.loc[dev.split.eq('train'),'id'].tolist()
        val_ids=dev.loc[dev.split.eq('val'),'id'].tolist()
        test_ids=test.id.drop_duplicates().tolist()
        y=dev.set_index('id').pki.to_dict()
        assert len(y)==len(dev) and len(test)==len(test_ids) and test.source_row.is_unique
        for method in args.method:
            folder=args.output/'gnn_predictions'/target/method
            folder.mkdir(parents=True,exist_ok=True)
            for seed in args.seed:
                dest=folder/f'seed_{seed}.csv'
                if dest.is_file():
                    existing=pd.read_csv(dest)
                    # Original weights and predictions were frozen before the scoring-source correction.
                    # The receipt maps only these four exact code+data digests to their earlier signatures.
                    earlier=json.loads((HERE/'gnn_scoring_revision.json').read_text()).get(key)
                    assert existing.id.tolist()==test.id.tolist() and existing.signature.isin([key,earlier]).all()
                    continue
                start=monotonic()
                pred,best=predict_gnn(method,structures,fit_ids,val_ids,test_ids,y,seed,'regression',
                                      args.cache,args.device)
                frame=test.merge(pd.DataFrame(dict(id=test_ids,prediction=pred[:,0])),validate='one_to_one')
                frame=frame.assign(target=target,method=method,seed=seed,epoch=best,signature=key,
                                   n_fit=len(fit_ids),n_val=len(val_ids))
                frame.to_csv(dest.with_suffix('.tmp'),index=False)
                dest.with_suffix('.tmp').replace(dest)
                print(target,method,seed,best,round(monotonic()-start,1),'s',flush=True)


def score(args):
    parts=[]
    for target in TASKS:
        work=args.root/TASKS[target]
        if target=='CHEMBL5023_Ki':
            truth=pd.read_csv(work/'test_truth.csv',usecols=['source_row','id','pki','cliff_mol'])
        else:
            truth=pd.read_csv(HERE.parent/'benchmark_truth.csv').query('target==@target').rename(columns={'cliff':'cliff_mol'})
        assert truth.cliff_mol.isin([0,1]).all() and np.isfinite(truth.pki).all() and truth.id.is_unique
        for method in METHODS:
            for seed in SEEDS:
                dest=args.output/'gnn_predictions'/target/method/f'seed_{seed}.csv'
                frame=pd.read_csv(dest)
                assert frame.method.eq(method).all() and frame.seed.eq(seed).all() and frame.target.eq(target).all()
                assert set(zip(frame.id,frame.source_row))==set(zip(truth.id,truth.source_row))
                assert np.isfinite(frame.prediction).all()
                out=frame.merge(truth,on=['id','source_row'],validate='one_to_one')
                for name,g in [('all',out),('cliff',out[out.cliff_mol.eq(1)])]:
                    rmse=float(np.mean((g.pki-g.prediction)**2)**0.5)
                    parts.append((target,method,seed,name,len(g),rmse,int(g.epoch.iloc[0])))
    df=pd.DataFrame(parts,columns=['target','method','seed','cohort','n','rmse','best_epoch'])
    df.to_csv(args.output/'gnn_activity_by_seed.csv',index=False)
    df.groupby(['target','method','cohort','n']).rmse.agg(['count','mean','std']).reset_index().to_csv(
        args.output/'gnn_activity_summary.csv',index=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['fit','score'])
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--output',type=Path,default=HERE)
    p.add_argument('--cache',type=Path,default=Path(gettempdir())/'paper3-five-gnn-3d')
    p.add_argument('--target',nargs='+',choices=list(TASKS),default=list(TASKS))
    p.add_argument('--method',nargs='+',choices=METHODS,default=list(METHODS))
    p.add_argument('--seed',nargs='+',type=int,choices=SEEDS,default=list(SEEDS))
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    p.add_argument('--threads',type=int,default=2)
    args=p.parse_args()
    torch.set_num_threads(args.threads)
    if args.stage=='fit':
        fit(args)
    else:
        score(args)
