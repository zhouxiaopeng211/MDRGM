"""在已有身份划分内建立悬崖训练集；盲查询清单沿用原实验的官方悬崖测试行。"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold


HERE = Path(__file__).resolve().parent
SOURCES = {
    "GR": ("CHEMBL2034_Ki", "gr-validation-neighbors"),
    "GSK3b": ("CHEMBL262_Ki", "gsk-threshold-confirm"),
    "H1": ("CHEMBL231_Ki", "h1-threshold-confirm"),
    "MDM2": ("CHEMBL5023_Ki", "mtac-mdm2-benchmark"),
}
FP = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)


def smiles_close(left, right):
    """Levenshtein 相似度需达到 0.90。只在仍有可能达标的对角带内计算编辑距离。"""
    limit = max(len(left), len(right)) // 10
    if abs(len(left) - len(right)) > limit:
        return False
    previous = list(range(len(right) + 1))
    for i, atom in enumerate(left, 1):
        low, high = max(1, i - limit), min(len(right), i + limit)
        current = [limit + 1] * (len(right) + 1)
        current[0] = i
        for j in range(low, high + 1):
            current[j] = min(previous[j] + 1, current[j-1] + 1,
                             previous[j-1] + (atom != right[j-1]))
        if min(current) > limit:
            return False
        previous = current
    return previous[-1] <= limit


def descriptors(smiles):
    mol = Chem.MolFromSmiles(smiles)
    try:
        generic = MurckoScaffold.MakeScaffoldGeneric(mol)
    except (ValueError, RuntimeError):
        generic = MurckoScaffold.GetScaffoldForMol(mol)
    return FP.GetFingerprint(mol), FP.GetFingerprint(generic)


def find_pairs(dev, structures, is_mdm2, fixed_train=None):
    # 第一次只传入 T，第二次只允许 V 对已入选的 T 或另一 V 作验证；V 永远不能补入 T。
    ids = list(dev.index)
    y = dev.pki.to_numpy()
    features = [descriptors(structures.at[i]) for i in ids]
    fps, skeletons = map(list, zip(*features))
    rows = []
    for j, right in enumerate(ids):
        full_sim = DataStructs.BulkTanimotoSimilarity(fps[j], fps[:j])
        frame_sim = DataStructs.BulkTanimotoSimilarity(skeletons[j], skeletons[:j])
        for i, left in enumerate(ids[:j]):
            if fixed_train is not None and left in fixed_train and right in fixed_train:
                continue
            # pKi 差 1 恰为十倍，容差只用于避免等号处的浮点误差。
            delta = abs(y[i] - y[j])
            if delta <= 1 + 1e-10 or (is_mdm2 and full_sim[i] == 1):
                continue
            if full_sim[i] >= .9:
                criterion = "ECFP4"
            elif frame_sim[i] >= .9:
                criterion = "generic_framework"
            elif smiles_close(structures.at[left], structures.at[right]):
                criterion = "SMILES"
            else:
                continue
            rows.append((left, right, delta, criterion))
    return pd.DataFrame(rows, columns=["id_1", "id_2", "abs_delta_pki", "qualifying_similarity"])


def build(target, root, output):
    chembl, name = SOURCES[target]
    source, dest = root / name, output / "data" / target
    dev = pd.read_csv(source / "development.csv").set_index("id")
    smi = pd.read_csv(source / "structures.csv").set_index("id").smiles
    train, val = dev[dev.split == "train"], dev[dev.split == "val"]
    assert dev.index.is_unique and smi.index.is_unique and np.isfinite(dev.pki).all()
    # 上游公开表已提供其规范化写法。新版 RDKit 可能序列化成另一个等价字符串，
    # 对编辑距离会有影响；筛样用发布时的 SMILES，模型继续用项目原有规范结构。
    source_rows = pd.read_csv(source / "source_rows.csv", usecols=["id", "raw_smiles", "original_split"])
    strings = source_rows[source_rows.original_split == "train"].drop_duplicates("id").set_index("id").raw_smiles
    pairs_t = find_pairs(train, strings.loc[train.index], target == "MDM2")
    hard_t = set(pairs_t.id_1) | set(pairs_t.id_2)
    candidates = pd.concat([train.loc[train.index.isin(hard_t)], val])
    pairs_v = find_pairs(candidates, strings.loc[candidates.index], target == "MDM2", hard_t)
    hard_v = (set(pairs_v.id_1) | set(pairs_v.id_2)) & set(val.index)
    selected = dev.loc[dev.index.isin(hard_t | hard_v)].copy()
    assert hard_t and hard_v and len(selected) == len(hard_t) + len(hard_v)

    # 以下步骤仅裁定测试计分人群，开发数据和困难参考库已由上述步骤独立确定。
    fields = ["id", "source_row", "pki", "cliff_mol"]
    if target == "MDM2":
        truth = pd.read_csv(source / "test_truth.csv", usecols=fields)
    else:
        truth = pd.read_csv(HERE.parents[1] / "benchmark_truth.csv")
        truth = truth.loc[truth.target == chembl].rename(columns={"cliff": "cliff_mol"})[fields]
    original = pd.read_csv(source / "test_queries.csv")[["id", "source_row"]]
    assert original.id.is_unique and truth.id.is_unique and set(original.id).isdisjoint(dev.index)
    checked = original.merge(truth, on=["id", "source_row"], validate="one_to_one")
    assert len(checked) == len(original) == len(truth) and checked.cliff_mol.isin([0, 1]).all()
    hard_test = checked[checked.cliff_mol == 1].copy()
    assert len(hard_test) and np.isfinite(hard_test.pki).all()
    dest.mkdir(parents=True, exist_ok=True)
    locked = output / "evaluation"
    locked.mkdir(parents=True, exist_ok=True)
    hard_test.to_csv(locked / f"{target}_truth.csv", index=False)
    selected.to_csv(dest / "development.csv")
    smi.loc[[*selected.index, *hard_test.id]].to_csv(dest / "structures.csv")
    pd.concat([pairs_t.assign(stage="train"), pairs_v.assign(stage="val")]).to_csv(
        dest / "development_cliff_pairs.csv", index=False)
    hard_test[["id", "source_row"]].to_csv(dest / "test_queries.csv", index=False)
    return dict(target=target, n_train=len(hard_t), n_val=len(hard_v), n_test=len(hard_test),
                n_ref=min(96, len(hard_t)), train_pairs=len(pairs_t), validation_pairs=len(pairs_v))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="四份原始实验工作目录的父目录")
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    sizes = []
    for target in SOURCES:
        sizes.append(build(target, args.root, args.output))
        print(sizes[-1], flush=True)
    pd.DataFrame(sizes).to_csv(args.output / "dataset_counts.csv", index=False)
