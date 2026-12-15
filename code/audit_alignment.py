"""在验证集已有的近邻边上，用 RDKit 比较两端结构，统计每个查询能收到几条差异边。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem import rdFMCS

from chem_edges import ChemicalEdges


def compare_pair(task):
    """每对只算一次。固定分子顺序和规范 SMILES，反方向共用同一个公共子结构。"""
    smiles_a, smiles_b, timeout = task
    mols = [Chem.MolFromSmiles(s) for s in (smiles_a, smiles_b)]
    result = rdFMCS.FindMCS(
        mols, timeout=timeout, atomCompare=rdFMCS.AtomCompare.CompareElements,
        bondCompare=rdFMCS.BondCompare.CompareOrderExact, matchValences=True,
        ringMatchesRingOnly=True, completeRingsOnly=True, matchChiralTag=False,
    )
    empty = dict(status="timeout" if result.canceled else "no_core", core_fraction=0.0,
                 core_atoms=0, residual_atoms_a=0, residual_atoms_b=0,
                 residual_bonds_a=0, residual_bonds_b=0, has_edit=False)
    if result.canceled or not result.numAtoms:
        return empty

    # 两边用同一个查询式回标。只数重原子和它们之间的键，不把手性单独作为差异。
    pattern = Chem.MolFromSmarts(result.smartsString)
    mappings = [mol.GetSubstructMatch(pattern) for mol in mols]
    if not all(mappings):
        return dict(empty, status="mapping_error")
    shared_heavy = {i for i, atom in enumerate(mappings[0])
                    if mols[0].GetAtomWithIdx(atom).GetAtomicNum() > 1}
    n_core = len(shared_heavy)
    if not n_core:
        return empty
    n_core_bonds = sum(b.GetBeginAtomIdx() in shared_heavy and b.GetEndAtomIdx() in shared_heavy
                       for b in pattern.GetBonds())
    n_heavy = [m.GetNumHeavyAtoms() for m in mols]
    n_heavy_bonds = [sum(b.GetBeginAtom().GetAtomicNum() > 1 and b.GetEndAtom().GetAtomicNum() > 1
                         for b in m.GetBonds()) for m in mols]
    residual_atoms = [n - n_core for n in n_heavy]
    residual_bonds = [n - n_core_bonds for n in n_heavy_bonds]
    return dict(status="aligned", core_atoms=n_core, core_fraction=n_core / max(n_heavy),
                residual_atoms_a=residual_atoms[0], residual_atoms_b=residual_atoms[1],
                residual_bonds_a=residual_bonds[0], residual_bonds_b=residual_bonds[1],
                has_edit=any(residual_atoms) or any(residual_bonds))


def audit(work, k, timeout, workers):
    # 读入验证结构和固定的五组遮盖，重用模型的参考近邻检索。全体查询都计入平均数。
    dev = pd.read_csv(work / "development.csv", usecols=["id", "split", "fold"], dtype={"id": str})
    val = dev.loc[dev.split == "val"].set_index("id")
    if set(val.fold) != set(range(5)):
        raise ValueError("请先运行 prepare 生成五组非空验证数据")
    structures = pd.read_csv(work / "structures.csv", usecols=["id", "smiles"], dtype={"id": str})
    smiles = structures.set_index("id").loc[val.index, "smiles"].to_dict()
    chemistry = ChemicalEdges(smiles, work / "cache", use_mmp=False)
    edges = []
    pairs = {}
    for fold in range(5):
        refs = val.index[val.fold != fold].tolist()
        for dst in val.index[val.fold == fold]:
            for src, similarity in chemistry.neighbors(dst, refs, k):
                a, b = sorted((src, dst))
                pairs[a, b] = (smiles[a], smiles[b], timeout)
                edges.append(dict(src=src, dst=dst, pair_a=a, pair_b=b, similarity=similarity))

    with ProcessPoolExecutor(max_workers=workers) as pool:
        outputs = dict(zip(pairs, pool.map(compare_pair, pairs.values(), chunksize=1)))
    for edge in edges:
        edge.update(outputs[edge["pair_a"], edge["pair_b"]])
    columns = ["src", "dst", "pair_a", "pair_b", "similarity", "status", "core_atoms",
               "core_fraction", "residual_atoms_a", "residual_atoms_b", "residual_bonds_a",
               "residual_bonds_b", "has_edit"]
    table = pd.DataFrame(edges, columns=columns)
    suffix = "" if (k, timeout) == (10, 1) else f"_k{k}_{timeout}s"
    table.to_csv(work / f"validation_alignment_edges{suffix}.csv", index=False)

    # min_fraction 表示公共重原子数至少占两个端点各自重原子数的比例。
    records = []
    aligned = table.status.eq("aligned")
    for threshold in (0.0, 0.5, 0.7, 0.8):
        usable = aligned & table.has_edit.eq(True) & table.core_fraction.ge(threshold)
        per_query = table.loc[usable].groupby("dst").size().reindex(val.index, fill_value=0)
        records.append(dict(k=k, rdkit=rdBase.rdkitVersion, timeout_seconds=timeout,
                            min_fraction=threshold, candidate_edges=len(table), unique_pairs=len(pairs),
                            queries=len(val), aligned_edges=int(aligned.sum()),
                            timeout_edges=int(table.status.eq("timeout").sum()),
                            mapping_errors=int(table.status.eq("mapping_error").sum()),
                            no_core_edges=int(table.status.eq("no_core").sum()),
                            useful_edges=int(usable.sum()), mean_per_query=per_query.mean(),
                            median_per_query=per_query.median(), covered_queries=int(per_query.gt(0).sum())))
    summary = pd.DataFrame(records)
    summary.to_csv(work / f"validation_alignment_summary{suffix}.csv", index=False)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=Path("runs/CHEMBL2034_Ki"))
    parser.add_argument("--neighbors", type=int, default=10)
    parser.add_argument("--timeout", type=int, default=1, help="每对最多搜索几秒，超时的边单列")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if min(args.neighbors, args.timeout, args.workers) < 1:
        parser.error("近邻数、超时秒数和进程数都需要正整数")
    print(audit(args.work, args.neighbors, args.timeout, args.workers).to_string(index=False))
