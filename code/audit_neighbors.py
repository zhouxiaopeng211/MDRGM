"""用已划定的验证集检验共享近邻数。每个查询只对本折允许的参考找 MMP。"""
import argparse
from pathlib import Path
from statistics import median

import pandas as pd

from chem_edges import ChemicalEdges


def audit(work, budgets):
    """逐次放宽同一份按相似度排序的名单。全参考结果显示单切割所能达到的覆盖上限。"""
    dev = pd.read_csv(work / "development.csv", usecols=["id", "split", "fold"], dtype={"id": str})
    val = dev.loc[dev.split == "val"].set_index("id")
    if set(val.fold) != set(range(5)):
        raise ValueError("请先运行 prepare 产生五个非空的验证分组")
    structures = pd.read_csv(work / "structures.csv", dtype={"id": str}).set_index("id")
    chem = ChemicalEdges(structures.loc[val.index].smiles.to_dict(), work / "cache", use_mmp=True)

    # 一次取得每个查询的全部合法近邻和匹配状态，各 k 只取同一列表的不同前缀。
    ordered = {}
    for fold in range(5):
        refs = val.index[val.fold != fold].tolist()
        for query in val.index[val.fold == fold]:
            neighbors = chem.neighbors(query, refs, len(refs))
            ordered[query] = [(s, chem.mmp_status(ref, query)) for ref, s in neighbors]

    rows = []
    for k in [*sorted(set(budgets)), None]:
        counts = []
        n_edges = n_error = 0
        top_similarity = []
        for neighbors in ordered.values():
            selected = neighbors[:k]
            counts.append(sum(status == "matched" for _, status in selected))
            n_error += sum(status == "error" for _, status in selected)
            n_edges += len(selected)
            if selected:
                top_similarity.append(selected[0][0])
        covered = sum(count > 0 for count in counts)
        rows.append(dict(k="all" if k is None else str(k), queries=len(counts),
                         covered=covered, coverage=covered / len(counts),
                         at_least_two=sum(count >= 2 for count in counts),
                         matched_edges=sum(counts), candidate_edges=n_edges, error_edges=n_error,
                         queries_with_neighbors=len(top_similarity),
                         median_top_similarity=median(top_similarity) if top_similarity else float("nan"),
                         top_similarity_ge_080=sum(s >= 0.8 for s in top_similarity)))
    result = pd.DataFrame(rows)
    result.to_csv(work / "validation_neighbor_coverage.csv", index=False)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=Path("runs/CHEMBL2034_Ki"))
    parser.add_argument("--neighbors", nargs="+", type=int, default=[10, 20, 40])
    args = parser.parse_args()
    if min(args.neighbors) < 1:
        parser.error("--neighbors 需要正整数")
    print(audit(args.work, args.neighbors).to_string(index=False))
