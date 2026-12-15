"""只用开发数据训练 A/B/C，再为官方测试清单逐行产生冻结的两跳预测。

在 input-root 下放置 ContextPred 的 contextpred.pth。按 TARGETS 列出的子目录
分别运行 run.py prepare（官方划分，split-seed 2026），再运行本脚本。
--stage fit 只选模型；--stage predict 读取已有权重和不含答案的查询清单。
预测表中的 prediction 为主结果，full_prediction 用于复核裁剪的数值影响。
"""
import argparse
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from chem_edges import ChemicalEdges, EDGE_SIZES
from encoder import encode_structures
from episodes import two_hop_query
from model import RelationRegressor
from run import WEIGHTS_HASH
from score import ARMS, reference_edges
from train import make_graph, train_one


TARGETS = {"CHEMBL2034_Ki": "gr-validation-neighbors", "CHEMBL262_Ki": "gsk-threshold-confirm",
           "CHEMBL231_Ki": "h1-threshold-confirm"}
SEEDS = (11, 22, 33)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def checkpoint(work, arm, seed):
    return work / f"seed_{seed}_r96" / arm / "best.pt"


def load_frozen(work, arm, seed, signature):
    """权重必须匹配开发数据、GIN 文件、训练协议和本次真正早停的完整日志。"""
    path = checkpoint(work, arm, seed)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    expected = dict(arm=arm, seed=seed, signature=signature, train_refs=96, patience=15,
                    neighbors=10, min_similarity=None, embedding_dim=300)
    if any(saved.get(key) != value for key, value in expected.items()):
        raise ValueError(f"权重与冻结协议不匹配：{path}")
    h = pd.read_csv(path.with_name("history.csv"))
    best = h.loc[h.val_rmse_pki.idxmin()]
    if int(best.epoch) != saved["epoch"] or len(h) != min(100, int(best.epoch) + 15):
        raise ValueError(f"权重与早停记录不匹配：{path}")
    np.testing.assert_allclose(best.val_rmse_pki, saved["validation_rmse"], rtol=0, atol=2e-7)
    return saved


def fit(work, weights, dev, structures, signature):
    # 已封存并核对过的权重可直接复用。此阶段不打开测试分子名单。
    need = []
    for seed in SEEDS:
        for arm in ARMS:
            if checkpoint(work, arm, seed).exists():
                load_frozen(work, arm, seed, signature)
            else:
                need.append((seed, arm))
    if not need:
        return
    smiles = structures.loc[dev.id].to_dict()
    chemistry = ChemicalEdges(smiles, work / "cache", use_mmp=any(arm == "ecfp_mmp" for _, arm in need))
    embeddings = encode_structures(smiles, weights, work / "cache")
    for seed, arm in need:
        train_one(dev, embeddings, chemistry, arm, seed, 100, "cpu", checkpoint(work, arm, seed).parent,
                  signature, neighbors=10, patience=15, train_refs=96)
        load_frozen(work, arm, seed, signature)


@torch.inference_mode()
def predict(target, work, weights, dev, structures, signature):
    # 所有查询的活性都不可见。同一批次中的不同查询之间也没有边。
    refs = dev.loc[dev.split.eq("val")].set_index("id").sort_index()
    test = pd.read_csv(work / "test_queries.csv", usecols=["source_row", "id"], dtype={"id": str})
    queries = sorted(test.id.unique())
    assert test.source_row.is_unique and set(queries).isdisjoint(dev.id)
    smiles = structures.loc[[*refs.index, *queries]].to_dict()
    chemistry = ChemicalEdges(smiles, work / "cache", use_mmp=True)
    embeddings = encode_structures(smiles, weights, work / "cache")
    _, coverage = reference_edges(chemistry, refs.reset_index(), test, neighbors=10, include_mmp=True)
    train_labels = dev.loc[dev.split.eq("train"), "pki"]
    mean, std = float(train_labels.mean()), float(train_labels.std(ddof=0)) or 1.0
    visible = ((refs.pki - mean) / std).to_dict()
    query_hash = digest(work / "test_queries.csv")
    cards, frames = [], []
    shared_edges = None
    for arm in ARMS:
        graph = make_graph(list(refs.index), queries, visible, embeddings, chemistry, arm, "cpu")
        src, dst = graph.edge_index
        assert ((src < len(refs)) | (src == dst)).all() and graph.node_features[graph.query_rows, -2:].count_nonzero() == 0
        # 比较三组真正传给模型的边表；评估用的覆盖标记也与 C 输入逐一核对。
        if shared_edges is None:
            shared_edges = graph.edge_index
        else:
            assert torch.equal(graph.edge_index, shared_edges)
        if arm == "ecfp_mmp":
            matched = graph.edge_attr[:, EDGE_SIZES["ecfp_delta"]].bool()
            counts = dst[matched].bincount(minlength=len(graph.node_ids))[graph.query_rows]
            np.testing.assert_array_equal(counts.numpy(), coverage.set_index("id").loc[queries, "n_mmp_neighbors"])
        for seed in SEEDS:
            saved = load_frozen(work, arm, seed, signature)
            np.testing.assert_allclose([saved["mean"], saved["std"]], [mean, std], rtol=0, atol=1e-10)
            model = RelationRegressor(300, use_mmp=arm == "ecfp_mmp")
            model.load_state_dict(saved["model"])
            model.eval()
            full = (model(graph)[graph.query_rows] * std + mean).numpy()
            estimates = []
            for query, row in zip(queries, graph.query_rows.tolist()):
                local = two_hop_query(graph, row)
                assert local.node_ids[local.query_rows.item()] == query and len(local.node_ids) <= 111
                estimate = model(local)[local.query_rows].item() * std + mean
                estimates.append((query, estimate, len(local.node_ids)))
            entries = pd.DataFrame(estimates, columns=["id", "prediction", "n_local_nodes"])
            entries["full_prediction"] = full
            frame = test.merge(entries, on="id", validate="many_to_one").merge(coverage, on="id", validate="many_to_one")
            assert len(frame) == len(test) and np.isfinite(frame.prediction).all() and np.isfinite(frame.full_prediction).all()
            frame["target"], frame["seed"], frame["arm"] = target, seed, arm
            frame["covered"] = frame.n_mmp_neighbors.gt(0)
            frames.append(frame)
            cards.append(dict(target=target, seed=seed, arm=arm, best_epoch=saved["epoch"],
                              validation_selection_rmse=saved["validation_rmse"],
                              checkpoint_sha256=digest(checkpoint(work, arm, seed)), signature=signature,
                              official_query_sha256=query_hash, n_refs=len(refs), n_test=len(test),
                              max_abs_difference_to_full=(frame.prediction - frame.full_prediction).abs().max()))
    return pd.concat(frames, ignore_index=True), pd.DataFrame(cards)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--target", nargs="+", choices=TARGETS, default=list(TARGETS))
    parser.add_argument("--stage", choices=["fit", "predict", "all"], default="all")
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    torch.set_num_threads(2)
    weights = args.input_root / "contextpred.pth"
    assert digest(weights) == WEIGHTS_HASH
    forecasts, cards = [], []
    for target in args.target:
        work = args.input_root / TARGETS[target]
        dev = pd.read_csv(work / "development.csv", dtype={"id": str})
        structures = pd.read_csv(work / "structures.csv", dtype={"id": str}).set_index("id").smiles
        signature = digest(work / "development.csv") + ":" + WEIGHTS_HASH
        if args.stage in ("fit", "all"):
            fit(work, weights, dev, structures, signature)
        if args.stage in ("predict", "all"):
            frame, receipt = predict(target, work, weights, dev, structures, signature)
            forecasts.append(frame)
            cards.append(receipt)
    if forecasts:
        args.output.mkdir(parents=True, exist_ok=True)
        pd.concat(forecasts, ignore_index=True).to_csv(args.output / "main_benchmark_predictions.csv", index=False)
        pd.concat(cards, ignore_index=True).to_csv(args.output / "main_benchmark_checkpoints.csv", index=False)
