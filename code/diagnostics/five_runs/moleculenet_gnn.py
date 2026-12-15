"""Fit the shared GIN, SchNet and D-MPNN on the fixed MoleculeNet splits."""
import argparse
import torch
from rdkit import RDLogger
import gnn_models
from gnn_models import predict_gnn
from gnn_geometry_guard import distances_or_missing
from moleculenet_prepare import DATA,SEEDS
from moleculenet_common import data, save

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--task",nargs="+",required=True)
    p.add_argument("--method",nargs="+",required=True)
    p.add_argument("--device",default="cpu")
    args=p.parse_args()
    gnn_models.distances=distances_or_missing
    torch.set_num_threads(2)
    RDLogger.DisableLog("rdApp.*")
    for task in args.task:
        folder,endpoints,dev,q,anchors=data(task)
        structures={**dev.smiles.to_dict(),**q.smiles.to_dict()}
        ids=[dev[dev.split.eq(s)].index.tolist() for s in ("T","V")]
        targets=dict(zip(dev.index,dev[endpoints].to_numpy()))
        for method in args.method:
            for seed in SEEDS:
                if (folder/"predictions"/f"{method}_{seed}.csv").is_file():
                    continue
                a,epoch=predict_gnn(method,structures,*ids,q.index.tolist(),targets,seed,
                                    "regression" if task=="ESOL" else "classification",
                                    DATA/"geometry",device=args.device)
                save(folder,method,seed,q.index,endpoints,a,epoch)
                print(task,method,seed,epoch,flush=True)
