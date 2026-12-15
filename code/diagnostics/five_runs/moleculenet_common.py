"""Shared read-only split and blind prediction files for the MoleculeNet panel."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from moleculenet_prepare import DATA


def data(task):
    folder = DATA / task
    endpoints = json.loads((folder/"manifest.json").read_text())["endpoints"]
    dev = pd.read_csv(folder/"development.csv").set_index("id").sort_index()
    query = pd.read_csv(folder/"queries.csv").set_index("id").sort_index()
    anchors = pd.read_csv(folder/"anchors.csv").id.tolist()
    assert dev.index.is_unique and query.index.is_unique and not set(dev.index) & set(query.index)
    assert set(anchors) <= set(dev[dev.split.eq("T")].index)
    return folder, endpoints, dev, query, anchors


def metric(actual, predicted, regression):
    if regression:
        return float(np.sqrt(np.nanmean((actual-predicted)**2)))
    scores=[]
    for i in range(actual.shape[1]):
        ok=np.isfinite(actual[:,i])
        if len(np.unique(actual[ok,i]))==2:
            scores.append(roc_auc_score(actual[ok,i], predicted[ok,i]))
    if not scores:
        raise ValueError("No evaluable binary endpoint")
    return float(np.mean(scores))


def save(folder, method, seed, ids, endpoints, array, epoch):
    out=pd.DataFrame(np.asarray(array).reshape(len(ids),len(endpoints)), columns=endpoints, index=ids)
    assert np.isfinite(out.to_numpy()).all() and out.index.is_unique
    out.index.name="id"
    out["best_epoch"]=epoch
    where=folder / "predictions" / f"{method}_{seed}.csv"
    where.parent.mkdir(exist_ok=True)
    tmp=where.with_suffix(".tmp")
    out.to_csv(tmp)
    tmp.replace(where)
