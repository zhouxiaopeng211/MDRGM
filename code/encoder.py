"""用 Hu 等人的 ContextPred GIN 权重生成固定的分子结构向量。

原实现为 snap-stanford/pretrain-gnns 的 chem/model.py 和 chem/loader.py。
这里只实现权重所需的 GIN 前向，用纯 PyTorch 兼容现代依赖。
"""

import hashlib
import json
from io import BytesIO
from pathlib import Path
from uuid import uuid4
from zipfile import BadZipFile

import numpy as np
import torch
from rdkit import Chem, rdBase
from torch import nn


ENCODER_DIM = 300
_CACHE_VERSION = "hu-contextpred-gin-5x300-last-mean-v1"
_CHIRALITY = [
    Chem.ChiralType.CHI_UNSPECIFIED,
    Chem.ChiralType.CHI_TETRAHEDRAL_CW,
    Chem.ChiralType.CHI_TETRAHEDRAL_CCW,
]
_BOND_TYPE = [Chem.BondType.SINGLE, Chem.BondType.DOUBLE, Chem.BondType.TRIPLE, Chem.BondType.AROMATIC]
_BOND_DIRECTION = [Chem.BondDir.NONE, Chem.BondDir.ENDUPRIGHT, Chem.BondDir.ENDDOWNRIGHT]


class _GINConv(nn.Module):
    def __init__(self):
        super().__init__()
        dim = ENCODER_DIM
        self.mlp = nn.Sequential(nn.Linear(dim, 2 * dim), nn.ReLU(), nn.Linear(2 * dim, dim))
        self.edge_embedding1 = nn.Embedding(6, dim)
        self.edge_embedding2 = nn.Embedding(3, dim)

    def forward(self, h, edge_index, edge_attr):
        source, target = edge_index
        bond = self.edge_embedding1(edge_attr[:, 0]) + self.edge_embedding2(edge_attr[:, 1])
        messages = h[source] + bond
        aggregated = torch.zeros_like(h).index_add_(0, target, messages)
        return self.mlp(aggregated)


class _ContextPredGIN(nn.Module):
    def __init__(self):
        super().__init__()
        self.x_embedding1 = nn.Embedding(120, ENCODER_DIM)
        self.x_embedding2 = nn.Embedding(3, ENCODER_DIM)
        self.gnns = nn.ModuleList(_GINConv() for _ in range(5))
        self.batch_norms = nn.ModuleList(nn.BatchNorm1d(ENCODER_DIM) for _ in self.gnns)

    def forward(self, atom_features, edge_index, edge_attr):
        h = self.x_embedding1(atom_features[:, 0]) + self.x_embedding2(atom_features[:, 1])
        for layer, (convolution, batch_norm) in enumerate(zip(self.gnns, self.batch_norms)):
            h = batch_norm(convolution(h, edge_index, edge_attr))
            if layer < len(self.gnns) - 1:
                h = h.relu()
        return h


def _batch_graphs(items: list[tuple[str, str]]) -> tuple:
    atoms, edges, bonds, groups = [], [], [], []
    for group, (identifier, smiles) in enumerate(items):
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None or molecule.GetNumAtoms() == 0:
            raise ValueError(f"Hu GIN 无法解析结构 {identifier}（{smiles}）")
        offset = len(atoms)
        try:
            for atom in molecule.GetAtoms():
                atomic_number = atom.GetAtomicNum()
                if atomic_number not in range(1, 119):
                    raise ValueError(f"原子序数 {atomic_number}")
                atoms.append((atomic_number - 1, _CHIRALITY.index(atom.GetChiralTag())))
                groups.append(group)
            for bond in molecule.GetBonds():
                begin = offset + bond.GetBeginAtomIdx()
                end = offset + bond.GetEndAtomIdx()
                attribute = (_BOND_TYPE.index(bond.GetBondType()), _BOND_DIRECTION.index(bond.GetBondDir()))
                edges.extend(((begin, end), (end, begin)))
                bonds.extend((attribute, attribute))
        except ValueError as exc:
            raise ValueError(f"Hu GIN 权重不支持结构 {identifier}（{smiles}）的原子或键类型：{exc}") from exc

    # 上游 GIN 每层都添加同样的自环，独立使用键类型索引 4。
    edges.extend((i, i) for i in range(len(atoms)))
    bonds.extend([(4, 0)] * len(atoms))
    return (
        torch.tensor(atoms, dtype=torch.long),
        torch.tensor(edges, dtype=torch.long).T,
        torch.tensor(bonds, dtype=torch.long),
        torch.tensor(groups, dtype=torch.long),
    )


def _read_cache(cache_file: Path, ids: list[str]) -> np.ndarray | None:
    try:
        with np.load(cache_file, allow_pickle=False) as saved:
            embeddings = saved["embeddings"]
            if (
                saved["ids"].tolist() == ids
                and embeddings.shape == (len(ids), ENCODER_DIM)
                and embeddings.dtype == np.float32
                and np.isfinite(embeddings).all()
            ):
                return embeddings
    except (OSError, EOFError, KeyError, ValueError, BadZipFile):
        pass
    return None


def encode_structures(
    smiles_by_id: dict[str, str], checkpoint: Path, cache_dir: Path
) -> dict[str, np.ndarray]:
    """以原子末层向量的均值表示分子，返回按 ID 索引的 300 维 float32。

    checkpoint 必须是官方 contextpred.pth 或同结构的 Hu GIN state_dict。
    缓存同时绑定权重内容、RDKit 版本和全部 ID–SMILES，输入变化会重新编码。
    """
    if not smiles_by_id:
        return {}
    checkpoint = Path(checkpoint)
    weights_bytes = checkpoint.read_bytes()
    items = sorted(smiles_by_id.items())
    ids = [identifier for identifier, _ in items]
    signature = (_CACHE_VERSION, hashlib.sha256(weights_bytes).hexdigest(), rdBase.rdkitVersion, items)
    key = hashlib.sha256(json.dumps(signature, ensure_ascii=False).encode("utf-8")).hexdigest()
    cache_dir = Path(cache_dir)
    cache_file = cache_dir / f"contextpred-{key}.npz"
    cached = _read_cache(cache_file, ids)
    if cached is not None:
        return dict(zip(ids, cached))

    # 读取的权重与缓存键对应，构造和加载模型不改变主训练随机数状态。
    weights = torch.load(BytesIO(weights_bytes), map_location="cpu", weights_only=True)
    with torch.random.fork_rng(devices=[]):
        model = _ContextPredGIN()
    try:
        model.load_state_dict(weights, strict=True)
    except (TypeError, RuntimeError) as exc:
        raise ValueError(f"权重 {checkpoint} 与 Hu ContextPred 5 层 GIN 不兼容") from exc
    model.eval().requires_grad_(False)

    batches = []
    with torch.inference_mode():
        for begin in range(0, len(items), 64):
            batch = items[begin:begin + 64]
            atoms, edges, bonds, groups = _batch_graphs(batch)
            node_embeddings = model(atoms, edges, bonds)
            pooled = node_embeddings.new_zeros((len(batch), ENCODER_DIM))
            pooled.index_add_(0, groups, node_embeddings)
            pooled /= torch.bincount(groups, minlength=len(batch)).unsqueeze(1)
            batches.append(pooled.numpy())
    embeddings = np.concatenate(batches)
    if not np.isfinite(embeddings).all():
        raise ValueError(f"权重 {checkpoint} 生成了非有限的分子向量")

    cache_dir.mkdir(parents=True, exist_ok=True)
    staged = cache_dir / f".contextpred-{uuid4().hex}.npz"
    try:
        np.savez(staged, ids=np.asarray(ids), embeddings=embeddings)
        staged.replace(cache_file)
    finally:
        staged.unlink(missing_ok=True)
    return dict(zip(ids, embeddings))
