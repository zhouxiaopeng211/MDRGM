"""统一 T-only 拟合；模型冻结后逐分子编码测试结构并预测。"""
import argparse
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.svm import SVR
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from main_benchmark import TARGETS, WEIGHTS_HASH, digest
from encoder import encode_structures

TARGETS = {**TARGETS, "CHEMBL5023_Ki": "mtac-mdm2-benchmark"}
SEEDS = (11, 22, 33, 44, 55)
MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024, includeChirality=False)


def fingerprint(smiles):
    return [MORGAN.GetFingerprint(Chem.MolFromSmiles(s)) for s in smiles]


def bits(fps):
    return np.array(fps, dtype=np.float64)


def similar(queries, refs):
    return np.array([DataStructs.BulkTanimotoSimilarity(fp, refs) for fp in queries])


def run(root, target, directory):
    work = root / directory
    out = HERE / "classical" / target
    out.mkdir(parents=True, exist_ok=True)
    dev = pd.read_csv(work / "development.csv").set_index("id").sort_index()
    t = dev[dev.split.eq("train")]
    assert dev.index.is_unique and set(dev.split) == {"train", "val"}
    smi = pd.read_csv(work / "structures.csv", usecols=["id", "smiles"]).set_index("id").smiles
    assert smi.index.is_unique
    fps = fingerprint(smi.loc[t.index])
    x, gram, y = bits(fps), similar(fps, fps), t.pki.to_numpy()
    bank = sorted(np.random.default_rng(2026).choice(t.index, min(96, len(t)), replace=False))
    pd.Series(bank, name="id").to_csv(out / "reference_ids.csv", index=False)
    assert digest(root / "contextpred.pth") == WEIGHTS_HASH
    enc = encode_structures(smi.loc[t.index].to_dict(), root / "contextpred.pth", out / "cache")
    gx = np.array([enc[i] for i in t.index], dtype=np.float64)
    models = {}
    # 每个种子单独调用拟合；确定性算法的标准差由五份实际预测得出。
    for seed in SEEDS:
        models[seed] = {
            "RF": RandomForestRegressor(n_estimators=256, max_features=1., n_jobs=2,
                                        random_state=seed).fit(x, y),
            "SVR": SVR(kernel="precomputed", C=1, epsilon=0.1).fit(gram, y),
            "ECFP-Ridge": Ridge(alpha=1., solver="cholesky").fit(x, y),
            "GIN-Ridge": Ridge(alpha=1., solver="cholesky").fit(gx, y),
        }

    # 所有参数已定。没有查询之间的相似度或测试标签进入任何预测。
    q = pd.read_csv(work / "test_queries.csv", usecols=["id", "source_row"])
    assert q.source_row.is_unique and set(q.id).isdisjoint(dev.index)
    qfps = fingerprint(smi.loc[q.id])
    qx, cross = bits(qfps), similar(qfps, fps)
    qenc = encode_structures(smi.loc[q.id.unique()].to_dict(), root / "contextpred.pth", out / "cache")
    qg = np.array([qenc[i] for i in q.id], dtype=np.float64)
    idx = t.index.get_indexer(bank)
    rows = []
    for seed, fitted in models.items():
        scores = cross[:, idx]
        top = np.argsort(-scores, axis=1, kind="stable")[:, :10]
        weight = np.take_along_axis(scores, top, axis=1)
        knn = np.divide((weight * y[idx][top]).sum(1), weight.sum(1),
                        out=np.full(len(q), y[idx].mean()), where=weight.sum(1) != 0)
        values = {"kNN": knn, "Mean": np.full(len(q), y.mean())}
        for model, features in (("RF", qx), ("SVR", cross), ("ECFP-Ridge", qx), ("GIN-Ridge", qg)):
            values[model] = fitted[model].predict(features)
        for model, prediction in values.items():
            assert np.isfinite(prediction).all()
            rows.append(q.assign(target=target, model=model, seed=seed, prediction=prediction))
    path = out / "predictions.csv"
    pd.concat(rows, ignore_index=True).to_csv(path, index=False)
    (out / "receipt.json").write_text(json.dumps(dict(target=target, n_train=len(t), n_dev=len(dev),
        n_test=len(q), seeds=SEEDS, development_sha256=digest(work / "development.csv"),
        reference_sha256=digest(out / "reference_ids.csv"), predictions_sha256=digest(path)), indent=2))
    print(target, len(rows), "model/seed predictions", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    for target, directory in TARGETS.items():
        run(args.root, target, directory)
