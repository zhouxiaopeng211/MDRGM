"""只做评分：逐个检查难例测试身份、训练回执和五次预测，并重算相同测试行的全量训练基线。"""
from hashlib import sha256
from pathlib import Path
import json

import numpy as np
import pandas as pd

from prepare_hard import HERE, SOURCES


SEEDS = (11, 22, 33, 44, 55)
ARMS = {"A": "scalar", "B": "ecfp_delta", "C": "ecfp_mmp", "GSL-MPP": "GSL-MPP"}
GNNS = ("GIN", "SchNet", "D-MPNN")
MODELS = ("C", "GSL-MPP", *GNNS, "kNN", "A", "B", "RF", "SVR", "ECFP-Ridge", "GIN-Ridge", "Mean")
KEY = ["id", "source_row"]
FIVE = HERE.parent


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def check_bank(target, chembl, dev):
    ids = sorted(dev[dev.split == "train"].id)
    expected = sorted(np.random.default_rng(2026).choice(ids, min(96, len(ids)), replace=False))
    folders = [HERE / "pred_other" / target,
               *(HERE / "pred_rel" / s / chembl for s in ("strict_graph", "strict_gsl"))]
    for folder in folders:
        assert pd.read_csv(folder / "reference_ids.csv").id.tolist() == expected


def blind_file(target, chembl, model, seed, work, counts):
    if model in ARMS:
        arch = "strict_gsl" if model == "GSL-MPP" else "strict_graph"
        folder = HERE / "pred_rel" / arch / chembl / ARMS[model] / f"s{seed}"
        receipt = json.loads((folder / "receipt.json").read_text())
        assert receipt["seed"] == seed and receipt["target"] == chembl
        assert receipt["checkpoint_sha256"] == digest(folder / "best.pt")
        assert receipt["queries_sha256"] == digest(work / "test_queries.csv")
        assert receipt.get("dev_sha", receipt.get("development_sha256")) == digest(work / "development.csv")
        assert [receipt[k] for k in ("train_ids", "val_ids", "test_rows", "known_refs")] == counts
        return folder / "predictions.csv"
    folder = HERE / "pred_other" / target / model
    path = folder / f"seed_{seed}.csv"
    receipt = json.loads((folder / "receipt.json").read_text())
    assert receipt["target"] == chembl and receipt["method"] == model
    for name in ("development.csv", "structures.csv", "test_queries.csv"):
        assert receipt["input_sha256"][name] == digest(work / name)
    assert receipt["seed_predictions_sha256"][str(seed)] == digest(path)
    return path


def original_predictions(chembl, model, seed, classical):
    if model in ARMS:
        arch = "strict_gsl" if model == "GSL-MPP" else "strict_graph_cuda"
        return pd.read_csv(FIVE / arch / chembl / ARMS[model] / f"s{seed}" / "predictions.csv")
    if model in GNNS:
        return pd.read_csv(FIVE / "gnn_predictions" / chembl / model / f"seed_{seed}.csv")
    return classical[(classical.model == model) & (classical.seed == seed)]


def rmse(group):
    assert np.isfinite(group[["pki", "prediction"]]).all().all()
    return float(np.sqrt(np.mean((group.pki - group.prediction) ** 2)))


def score():
    old = pd.read_csv(FIVE / "activity_five.csv")
    old = old[old.panel.isin(["主表", "基础附表"]) & (old.cohort == "悬崖")].set_index(["dataset", "model"])
    sizes = pd.read_csv(HERE / "dataset_counts.csv").set_index("target")
    summary, hashes = [], {}
    for target, (chembl, _) in SOURCES.items():
        work = HERE / "data" / target
        size = sizes.loc[target, ["n_train", "n_val", "n_test", "n_ref"]].tolist()
        dev, queries = pd.read_csv(work / "development.csv"), pd.read_csv(work / "test_queries.csv")
        assert queries.id.is_unique and queries.source_row.is_unique and set(queries.id).isdisjoint(dev.id)
        assert [sum(dev.split == "train"), sum(dev.split == "val"), len(queries)] == size[:3]
        check_bank(target, chembl, dev)
        files = {(m, s): blind_file(target, chembl, m, s, work, size) for m in MODELS for s in SEEDS}
        truth = pd.read_csv(HERE / "evaluation" / f"{target}_truth.csv")
        assert truth.cliff_mol.eq(1).all() and truth[KEY].equals(queries[KEY])
        klass = pd.read_csv(FIVE / "classical" / chembl / "predictions.csv")
        for model in MODELS:
            previous = old.loc[("GSK3β" if target == "GSK3b" else target, model)]
            assert previous.n == len(truth)
            values = []
            for seed in SEEDS:
                path = files[model, seed]
                p = pd.read_csv(path)
                tag = p["arm"] if model in ARMS else p["model"]
                assert tag.eq(ARMS.get(model, model)).all() and p.target.eq(chembl).all() and p.seed.eq(seed).all()
                assert len(p) == len(truth) and set(p.id) == set(truth.id)
                matched = truth.merge(p[KEY + ["prediction"]], on=KEY, validate="one_to_one")
                baseline = original_predictions(chembl, model, seed, klass)
                original = truth.merge(baseline[KEY + ["prediction"]], on=KEY, validate="one_to_one")
                assert len(matched) == len(original) == len(truth)
                np.testing.assert_allclose(rmse(original), previous[str(seed)], rtol=0, atol=1e-12)
                values.append(rmse(matched))
                hashes[path.relative_to(HERE).as_posix()] = digest(path)
            mean = float(np.mean(values))
            sd = float(np.std(values, ddof=1)) if len(set(values)) > 1 else 0.0
            summary.append(dict(target=target, model=model,
                                **{f"seed{s}": v for s, v in zip(SEEDS, values)},
                                mean=mean, sd=sd, n_test=len(truth), full_train_mean=previous["mean"],
                                delta_hard_minus_full=mean - previous["mean"]))
    assert len(summary) == 52 and len(hashes) == 260
    receipt = HERE / "prediction_hashes.json"
    if receipt.exists():
        assert json.loads(receipt.read_text()) == hashes, "盲测文件与上次评分的版本不同"
    else:
        receipt.write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    pd.DataFrame(summary).to_csv(HERE / "scores.csv", index=False)


if __name__ == "__main__":
    score()
