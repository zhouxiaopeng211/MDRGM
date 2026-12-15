"""在预测文件完成后计分。先按结构确定覆盖层，再将冻结的三组预测与官方真值对齐。"""
import hashlib
import json

import numpy as np
import pandas as pd
from chem_edges import MMP_ARMS, MCS_ARMS


ARMS = ("scalar", "ecfp_delta", "ecfp_mmp")
MCS_ARM = "ecfp_mcs70"
DEFAULT_NEIGHBORS = 10


def reference_edges(chemistry, val, queries, neighbors: int = DEFAULT_NEIGHBORS,
                    min_similarity: float | None = None, include_mcs: bool = False, include_mmp: bool = True):
    """按预测时的邻居预算复算共用入边，用于覆盖率和 kNN 评分。"""
    if isinstance(neighbors, bool) or not isinstance(neighbors, int) or neighbors < 1:
        raise ValueError("邻居预算必须是正整数")
    ref_y = val.set_index("id").pki.to_dict()
    edge_rows, summaries = [], []
    for dst in queries.id.unique():
        incoming = chemistry.neighbors(dst, ref_y, neighbors, min_similarity=min_similarity)
        weighted_sum, weight = 0.0, 0.0
        for src, similarity in incoming:
            edge_rows.append((src, dst, similarity))
            weighted_sum += similarity * ref_y[src]
            weight += similarity
        baseline = weighted_sum / weight if weight else val.pki.mean()
        summaries.append((dst, len(incoming), incoming[0][1] if incoming else 0, baseline))
    edges = pd.DataFrame(edge_rows, columns=["ref_id", "query_id", "similarity"])
    stats = pd.DataFrame(summaries, columns=["id", "n_neighbors", "max_similarity", "knn"])
    pairs = list(zip(edges.ref_id, edges.query_id))
    if include_mmp:
        fragments = []
        for src, dst in pairs:
            status = chemistry.mmp_status(src, dst)
            transform = chemistry.transformation(src, dst) if status == "matched" else None
            fragments.append((status, *(transform or ("", "", ""))))
        edges = edges.join(pd.DataFrame(fragments, columns=["status", "from_smiles", "to_smiles", "constant"]))
        counts = edges.loc[edges.status == "matched"].groupby("query_id").size()
        stats["n_mmp_neighbors"] = stats.id.map(counts).fillna(0).astype(int)
    if include_mcs:
        chemistry.prepare_mcs(pairs)
        edges["mcs_status"] = [chemistry.mcs_status(src, dst) for src, dst in pairs]
        counts = edges.loc[edges.mcs_status == "matched"].groupby("query_id").size()
        stats["n_mcs_neighbors"] = stats.id.map(counts).fillna(0).astype(int)
    return edges, stats


def score(work, folder, chemistry, val, queries, data_key, seed, neighbors: int = DEFAULT_NEIGHBORS,
          min_similarity: float | None = None, arms=ARMS, report_dir=None):
    """同一官方行在每组只有一个预测。缺少任何一行就报错，避免内连接悄悄删掉困难样本。"""
    keys = ["source_row", "id"]
    report_dir = folder if report_dir is None else report_dir
    report_dir.mkdir(parents=True, exist_ok=True)
    include_mmp = bool(MMP_ARMS.intersection(arms))
    include_mcs = bool(MCS_ARMS.intersection(arms))
    edges, counts = reference_edges(chemistry, val, queries, neighbors, min_similarity, include_mcs, include_mmp)
    frame = queries.merge(counts, on="id", validate="many_to_one")
    expected = pd.MultiIndex.from_frame(queries[keys]).sort_values()
    if not expected.is_unique:
        raise ValueError("测试行重复")
    inference_scope = None
    for arm in arms:
        pred = pd.read_csv(folder / arm / "predictions.csv", dtype={"id": str}, float_precision="round_trip")
        # 旧表来自完整参考图。允许整套旧表回读，但同一对照表的各组必须用相同预测范围。
        scopes = pred["inference_scope"].unique().tolist() if "inference_scope" in pred else ["all_refs"]
        if (len(scopes) != 1 or scopes[0] not in ("two_hop", "all_refs")
                or inference_scope is not None and inference_scope != scopes[0]):
            raise ValueError("预测文件混用了不同的局部范围，请用同一方案重新预测后再比较")
        inference_scope = scopes[0]
        weight_hash = hashlib.sha256((folder / arm / "best.pt").read_bytes()).hexdigest()
        # 只有原 top-10 历史允许省略预算。现有权重哈希同时绑定生成预测的 checkpoint。
        saved_threshold = pred.get("min_similarity", pd.Series(np.nan, index=pred.index))
        if min_similarity is None:
            consistent = saved_threshold.isna().all() and np.all(pred.get("neighbors", DEFAULT_NEIGHBORS) == neighbors)
        else:
            consistent = saved_threshold.eq(min_similarity).all()
        if not consistent:
            raise ValueError(f"{arm} 的预测与评分选边规则不符，请重新预测")
        if (not pd.MultiIndex.from_frame(pred[keys]).sort_values().equals(expected)
                or not np.isfinite(pred.y_pred).all()
                or not (pred.data_key == data_key).all()
                or not (pred.checkpoint_sha256 == weight_hash).all()
                or not (pred.arm == arm).all() or not (pred.seed == seed).all()):
            raise ValueError(f"{arm} 的预测没有对应当前数据、种子和完整测试行，请重新预测")
        frame = frame.merge(pred[keys + ["y_pred"]].rename(columns={"y_pred": arm}),
                            on=keys, validate="one_to_one")

    truth = pd.read_csv(work / "test_truth.csv", dtype={"id": str})
    if not pd.MultiIndex.from_frame(truth[keys]).sort_values().equals(expected):
        raise ValueError("测试真值的分子 ID 或源行与查询清单不一致")
    frame = frame.merge(truth, on=keys, validate="one_to_one")
    if include_mmp:
        frame["covered"] = frame.n_mmp_neighbors > 0
    if include_mcs:
        frame["mcs_covered"] = frame.n_mcs_neighbors > 0
    frame["neighbors"] = neighbors if min_similarity is None else None
    frame["min_similarity"] = min_similarity
    frame["inference_scope"] = inference_scope
    frame.to_csv(report_dir / "scored.csv", index=False)
    edges.to_csv(report_dir / "edges.csv", index=False)

    # 总体评分仅要求 pKi 有效。悬崖分层还要求官方标记为 1。
    valid = frame.loc[np.isfinite(frame.pki)]
    cliff = valid.loc[valid.cliff_mol == 1]
    cohorts = {"all": valid, "noncliff": valid.loc[valid.cliff_mol == 0], "cliff": cliff}
    if include_mmp:
        cohorts.update(cliff_covered=cliff.loc[cliff.covered], cliff_uncovered=cliff.loc[~cliff.covered])
    if include_mcs:
        cohorts.update(cliff_mcs_covered=cliff.loc[cliff.mcs_covered], cliff_mcs_uncovered=cliff.loc[~cliff.mcs_covered])
    rows = []
    for name, part in cohorts.items():
        n = len(part)
        row = dict(cohort=name, n=n, n_edges=int(part.n_neighbors.sum()),
                   mean_neighbors=part.n_neighbors.mean(), n_without_neighbors=int(part.n_neighbors.eq(0).sum()))
        if include_mmp:
            row.update(n_covered=int(part.covered.sum()), query_coverage=part.covered.mean(),
                       n_mmp_edges=int(part.n_mmp_neighbors.sum()))
            row["edge_coverage"] = row["n_mmp_edges"] / row["n_edges"] if row["n_edges"] else np.nan
        if include_mcs:
            row["n_mcs_edges"] = int(part.n_mcs_neighbors.sum())
            row["n_mcs_covered"] = int(part.mcs_covered.sum())
            row["mcs_query_coverage"] = part.mcs_covered.mean()
            row["mcs_edge_coverage"] = row["n_mcs_edges"] / row["n_edges"] if row["n_edges"] else np.nan
        for arm in (*arms, "knn"):
            row[f"rmse_{arm}"] = float(np.sqrt(((part[arm] - part.pki) ** 2).mean()))
        for label, left, right in (("B_minus_A", "ecfp_delta", "scalar"),
                                  ("C_minus_A", "ecfp_mmp", "scalar"), ("C_minus_B", "ecfp_mmp", "ecfp_delta"),
                                  ("D_minus_B", MCS_ARM, "ecfp_delta"), ("D_minus_C", MCS_ARM, "ecfp_mmp")):
            if left in arms and right in arms:
                row[label] = row[f"rmse_{left}"] - row[f"rmse_{right}"]
        rows.append(row)
    metrics = pd.DataFrame(rows)
    manifest = json.loads((work / "data_manifest.json").read_text(encoding="utf8"))
    metrics.insert(0, "target", manifest["target"])
    metrics.insert(1, "seed", seed)
    metrics.insert(2, "neighbors", neighbors if min_similarity is None else None)
    metrics["min_similarity"] = min_similarity
    metrics["inference_scope"] = inference_scope
    metrics["n_ref"] = len(val)
    metrics.to_csv(report_dir / "metrics.csv", index=False, na_rep="NA")
    # 额外检查高相似却没有匹配的候选边。按官方查询行计数，表中不含自环。
    high = edges.loc[edges.similarity >= 0.8]
    diagnostic = []
    for name in ("all", "cliff"):
        incoming = cohorts[name][["id"]].merge(high, left_on="id", right_on="query_id")
        row = dict(cohort=name, neighbors=neighbors if min_similarity is None else None,
                   min_similarity=min_similarity, n=len(incoming))
        if include_mmp:
            counts = incoming.status.value_counts()
            row.update({s: int(counts.get(s, 0)) for s in ("matched", "unmatched", "error")})
        if include_mcs:
            counts = incoming.mcs_status.value_counts()
            row.update({f"mcs_{s}": int(counts.get(s, 0)) for s in ("matched", "unmatched", "timeout", "error")})
        diagnostic.append(row)
    pd.DataFrame(diagnostic).to_csv(report_dir / "high_similarity_edges.csv", index=False)
    print(metrics[["cohort", "n", *[f"rmse_{arm}" for arm in arms]]]
          .to_string(index=False))
    print(f"无法计分的 pKi 记录 {len(frame) - len(valid)} 行；结果保存在 {report_dir}")
