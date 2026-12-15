"""用原主表的单分子网络和传统模型拟合困难子集；训练入口只读 T/V 和盲查询清单。"""
import argparse
import json
import sys
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory, gettempdir

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
FIVE = HERE.parent
sys.path.insert(0, str(FIVE))
import activity_classical as classical
import gnn_geometry_guard as geometry
import gnn_models

TARGETS = {"GR": "CHEMBL2034_Ki", "GSK3b": "CHEMBL262_Ki",
           "H1": "CHEMBL231_Ki", "MDM2": "CHEMBL5023_Ki"}
NETWORKS = ("GIN", "SchNet", "D-MPNN")
TRADITIONAL = ("RF", "SVR", "ECFP-Ridge", "GIN-Ridge", "Mean", "kNN")
SEEDS = (11, 22, 33, 44, 55)


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def fit(args, short):
    work = args.data / short
    target = TARGETS[short]
    output = args.out / short
    output.mkdir(parents=True, exist_ok=True)
    dev = pd.read_csv(work / "development.csv", usecols=["id", "split", "pki"])
    query = pd.read_csv(work / "test_queries.csv", usecols=["id", "source_row"])
    smiles = pd.read_csv(work / "structures.csv", usecols=["id", "smiles"]).set_index("id")
    train = dev.loc[dev.split == "train", "id"].tolist()
    val = dev.loc[dev.split == "val", "id"].tolist()
    labels = dev.set_index("id").pki.to_dict()
    assert dev.id.is_unique and set(dev.split) == {"train", "val"} and np.isfinite(dev.pki).all()
    assert query.id.is_unique and query.source_row.is_unique and set(query.id).isdisjoint(dev.id)
    assert smiles.index.is_unique and set(smiles.index) == set(dev.id) | set(query.id)
    files = [work / n for n in ("development.csv", "test_queries.csv", "structures.csv")]
    files += [Path(__file__), FIVE / "activity_classical.py", FIVE / "gnn_models.py",
              FIVE / "gnn_geometry_guard.py", FIVE.parent.parent / "encoder.py", args.root / "contextpred.pth"]
    inputs = {p.name: sha(p) for p in files}
    key = sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()

    def save(method, seed, values, epoch):
        assert len(values) == len(query) and np.isfinite(values).all()
        path = output / method / f"seed_{seed}.csv"
        path.parent.mkdir(exist_ok=True)
        frame = query.assign(prediction=values, target=target, model=method, seed=seed,
                             epoch=epoch, signature=key, n_fit=len(train), n_val=len(val))
        temp = path.with_suffix(".tmp")
        frame.to_csv(temp, index=False)
        temp.replace(path)

    if "classical" in args.models:
        # 旧入口按 HERE/classical 写结果；将其输出和结构缓存隔离在临时目录，
        # 保留原来的拟合参数、并列规则和相同96参考库，同时避免覆盖原实验。
        with TemporaryDirectory() as temp:
            classical.HERE = Path(temp)
            classical.run(args.root, target, work.resolve())
            stage = Path(temp) / "classical" / target
            bank = pd.read_csv(stage / "reference_ids.csv")
            assert set(bank.id) <= set(train) and len(bank) == min(96, len(train)) and bank.id.is_unique
            bank.to_csv(output / "reference_ids.csv", index=False)
            frame = pd.read_csv(stage / "predictions.csv")
            assert set(frame.model) == set(TRADITIONAL)
            for (method, seed), group in frame.groupby(["model", "seed"]):
                assert group.id.tolist() == query.id.tolist()
                save(method, seed, group.prediction.to_numpy(), None)

    # 与正式 SchNet 相同，构象失败只屏蔽距离边，不删除分子。失败记录写入独立目录。
    geometry.HERE = output
    gnn_models.distances = geometry.distances_or_missing
    for method in NETWORKS:
        if method not in args.models:
            continue
        for seed in SEEDS:
            path = output / method / f"seed_{seed}.csv"
            if path.is_file():
                frame = pd.read_csv(path)
                assert frame.id.tolist() == query.id.tolist() and frame.signature.eq(key).all()
                assert frame.model.eq(method).all() and frame.seed.eq(seed).all() and np.isfinite(frame.prediction).all()
                continue
            values, epoch = gnn_models.predict_gnn(method, smiles.smiles.to_dict(), train, val,
                query.id.tolist(), labels, seed, "regression", args.cache, args.device)
            save(method, seed, values[:, 0], epoch)
            print(short, method, seed, "best epoch", epoch, flush=True)

    # 每个模型有独立回执，即使按模型并行运行也不会互相覆盖。
    requested = [m for m in NETWORKS if m in args.models]
    if "classical" in args.models:
        requested.extend(TRADITIONAL)
    for method in requested:
        directory = output / method
        receipt = {"target": target, "method": method, "input_sha256": inputs,
                   "device": args.device if method in NETWORKS else "cpu",
                   "seed_predictions_sha256": {s: sha(directory / f"seed_{s}.csv") for s in SEEDS}}
        (directory / "receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="ContextPred 权重所在目录")
    parser.add_argument("--data", type=Path, default=HERE / "data")
    parser.add_argument("--out", type=Path, default=HERE / "pred_other")
    parser.add_argument("--cache", type=Path, default=Path(gettempdir()) / "paper3-hard-geometry")
    parser.add_argument("--targets", nargs="+", choices=TARGETS, default=list(TARGETS))
    parser.add_argument("--models", nargs="+", choices=["classical", *NETWORKS], default=["classical", *NETWORKS])
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    for short_name in args.targets:
        fit(args, short_name)
