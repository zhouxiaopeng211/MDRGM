"""用训练分子结构确定一个固定 Tanimoto 门槛，使查询的预期近邻数接近指定值。"""
import argparse
from collections import Counter
from pathlib import Path

import pandas as pd

from chem_edges import ChemicalEdges


def choose_threshold(work, n_refs=96, target_degree=10):
    # 只读取训练身份和结构。验证、测试的性质和结构都不参与门槛计算。
    split = pd.read_csv(work / "development.csv", usecols=["id", "split"], dtype={"id": str})
    ids = sorted(split.loc[split.split == "train", "id"])
    if not 1 <= target_degree <= n_refs < len(ids):
        raise ValueError("需要满足 1 ≤ 期望近邻数 ≤ 参考数 < 训练分子数")
    structures = pd.read_csv(work / "structures.csv", usecols=["id", "smiles"], dtype={"id": str})
    smiles = structures.set_index("id").loc[ids, "smiles"].to_dict()
    chem = ChemicalEdges(smiles, work / "cache", use_mmp=False)

    # 每个无序分子对只计一次。相似度为零的对也计入总数，门槛取严格正数。
    frequencies = Counter()
    for index, mol_id in enumerate(ids[1:], start=1):
        earlier = ids[:index]
        frequencies.update(s for _, s in chem.neighbors(mol_id, earlier, len(earlier)))
    if not frequencies:
        raise ValueError("训练分子对没有正相似度，无法校准正门槛")
    n_pairs = len(ids) * (len(ids) - 1) // 2
    kept = 0
    best_gap = None
    for threshold, count in sorted(frequencies.items(), reverse=True):
        kept += count
        # 随机抽 n_refs 个参考，预期度数为 n_refs × 合格对的比例。
        # 用整数比较误差。降序遍历时，完全并列取较低门槛。
        gap = abs(n_refs * kept - target_degree * n_pairs)
        if best_gap is None or gap <= best_gap:
            best_gap = gap
            best_threshold = threshold
            expected_degree = n_refs * kept / n_pairs
    return best_threshold, expected_degree, n_pairs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=Path("runs/CHEMBL2034_Ki"))
    parser.add_argument("--train-refs", type=int, default=96)
    parser.add_argument("--target-degree", type=int, default=10)
    args = parser.parse_args()
    threshold, degree, pairs = choose_threshold(args.work, args.train_refs, args.target_degree)
    print(f"训练分子对 {pairs}，每个查询预期 {degree:.3f} 个近邻")
    print(f"--min-similarity '{threshold}'")
