"""把一次指定的参考集、查询集组装成方向受限的分子关系图。"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import torch


from chem_edges import EDGE_SIZES, MCS_ARMS


@dataclass(frozen=True)
class Episode:
    """单次前向所需的数据。查询的监督真值由调用方另行保存。"""

    node_ids: tuple[str, ...]
    node_features: torch.Tensor
    edge_index: torch.Tensor
    edge_attr: torch.Tensor
    init_edge_weight: torch.Tensor
    query_rows: torch.Tensor

    def to(self, device: torch.device | str) -> Episode:
        """移动张量，保持原图对象、节点顺序和分子 ID 不变。"""
        return replace(
            self,
            node_features=self.node_features.to(device),
            edge_index=self.edge_index.to(device),
            edge_attr=self.edge_attr.to(device),
            init_edge_weight=self.init_edge_weight.to(device),
            query_rows=self.query_rows.to(device),
        )


def subgraph(graph: Episode, keep: torch.Tensor, query: int, star: bool = False) -> Episode:
    """按原图的节点编号裁出一个查询子图。保留入选边的方向与属性，不补选近邻。"""
    source, destination = graph.edge_index
    keep_edges = keep[source] & keep[destination]
    if star:
        keep_edges &= (source == destination) | (destination == query)
    old_ids = torch.where(keep)[0]
    remap = torch.full_like(keep, -1, dtype=torch.long)
    remap[old_ids] = torch.arange(len(old_ids), device=keep.device)
    indices = remap[graph.edge_index[:, keep_edges]]
    initial = graph.init_edge_weight[keep_edges]
    # 有邻居被裁掉的接收方重新归一化。其余接收方直接保留原来的入边权重。
    row = indices[1]
    dropped = row.bincount(minlength=len(old_ids)) != destination.bincount(minlength=len(keep))[old_ids]
    totals = initial.new_zeros(len(old_ids)).index_add_(0, row, initial)
    initial = torch.where(dropped[row], initial / totals[row], initial)
    return Episode(tuple(graph.node_ids[i] for i in old_ids.tolist()), graph.node_features[old_ids],
                   indices, graph.edge_attr[keep_edges], initial, remap[query].view(1))


def two_hop_query(graph: Episode, query: int) -> Episode:
    """从查询逆着消息方向找两次，取出查询、它的直接参考和这些参考的直接参考。"""
    source, destination = graph.edge_index
    keep = source.new_zeros(len(graph.node_ids), dtype=torch.bool)
    keep[query] = True
    for _ in range(2):
        keep[source[keep[destination]]] = True
    return subgraph(graph, keep, query)


def make_episode(
    ref_ids,
    query_ids,
    ref_z: dict[str, float],
    embeddings: dict[str, np.ndarray],
    chem,
    mode: str,
    k: int = 10,
    min_similarity: float | None = None,
) -> Episode:
    """构造参考→参考、参考→查询和每个节点恰好一个自环的图。

    `ref_z` 是已标准化的参考活性。查询的结构向量可以使用，查询活性
    从不读取。`edge_index` 第一行为来源，第二行为接收方，后续的
    边属性和标量权重按相同的边顺序排列。
    """
    refs = list(ref_ids)
    queries = list(query_ids)
    node_ids = tuple(refs + queries)
    if not node_ids:
        raise ValueError("关系图至少需要一个分子。")
    if len(set(node_ids)) != len(node_ids):
        raise ValueError("参考和查询必须互斥，且同一分子只能出现一次。")
    if k < 0:
        raise ValueError("近邻数量 k 不能为负数。")

    structural_features = np.stack([embeddings[molecule_id] for molecule_id in node_ids])
    if structural_features.ndim != 2 or not np.isfinite(structural_features).all():
        raise ValueError("分子结构表示必须是同长度的有限值向量。")

    # 两个通道分别存已标准化的实测值和可见标记。即使输入字典意外含有
    # 查询键，也只按参考名单读取数值，避免把查询真值拼入模型输入。
    activity = np.zeros((len(node_ids), 2), dtype=np.float32)
    activity[: len(refs), 0] = [ref_z[molecule_id] for molecule_id in refs]
    activity[: len(refs), 1] = 1.0
    if not np.isfinite(activity).all():
        raise ValueError("参考活性必须是有限的已标准化数值。")
    node_features = np.concatenate((structural_features.astype(np.float32), activity), axis=1)

    ref_rows = {molecule_id: row for row, molecule_id in enumerate(refs)}
    sources: list[int] = []
    destinations: list[int] = []
    similarities: list[float] = []
    attributes: list[np.ndarray] = []
    edge_size = EDGE_SIZES[mode]
    self_attr = np.zeros(edge_size, dtype=np.float32)

    # 只在本轮可见的参考库里选邻居。MCS 在同一批入选边上并行算一次，按无序分子对缓存。
    incoming = [chem.neighbors(molecule_id, refs, k, min_similarity=min_similarity) for molecule_id in node_ids]
    if mode in MCS_ARMS:
        chem.prepare_mcs((src, dst) for dst, edges in zip(node_ids, incoming) for src, _ in edges)

    for destination, (molecule_id, neighbors) in enumerate(zip(node_ids, incoming)):
        # 自环保留接收方本身的结构，且不赋予一条自我比较化学变换。
        sources.append(destination)
        destinations.append(destination)
        similarities.append(1.0)
        attributes.append(self_attr)

        seen_sources: set[str] = set()
        for source_id, similarity in neighbors:
            if source_id not in ref_rows or source_id == molecule_id:
                raise ValueError(f"发现非法邻边 {source_id} → {molecule_id}。")
            if source_id in seen_sources:
                raise ValueError(f"发现重复邻边 {source_id} → {molecule_id}。")
            if not 0.0 <= similarity <= 1.0:
                raise ValueError(f"邻边 {source_id} → {molecule_id} 的 Tanimoto 值无效。")
            if similarity == 0.0:
                continue
            seen_sources.add(source_id)

            # 查询用的是参考 → 查询方向的片段或指纹差。反向特征由
            # 化学边模块计算，组图时不交换源、目标，也不自动对称化。
            edge_attr = np.asarray(chem.features(source_id, molecule_id, mode), dtype=np.float32)
            if edge_attr.shape != (edge_size,):
                raise ValueError(f"邻边 {source_id} → {molecule_id} 的向量必须有 {edge_size} 维。")
            sources.append(ref_rows[source_id])
            destinations.append(destination)
            similarities.append(similarity)
            attributes.append(edge_attr)

    # 邻接矩阵的约定是 A[接收方, 来源]。稀疏表示中按 destinations
    # 汇总即做行归一化。自环分数为 1，因此每一行至少有一个正权重。
    initial_weights = np.asarray(similarities, dtype=np.float32)
    row_sums = np.bincount(destinations, weights=initial_weights, minlength=len(node_ids))
    initial_weights /= row_sums[destinations].astype(np.float32)

    return Episode(
        node_ids=node_ids,
        node_features=torch.from_numpy(node_features),
        edge_index=torch.tensor([sources, destinations], dtype=torch.long),
        edge_attr=torch.from_numpy(np.stack(attributes)),
        init_edge_weight=torch.from_numpy(initial_weights),
        query_rows=torch.arange(len(refs), len(node_ids), dtype=torch.long),
    )
