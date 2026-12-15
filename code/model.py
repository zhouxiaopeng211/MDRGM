"""带方向约束和有向化学边的两轮 GSL 分子活性回归。"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from chem_edges import EDGE_SIZES, MMP_FEATURE_SIZE
from episodes import Episode


class WeightedCosine(nn.Module):
    """在每个许可的邻边上计算多视角余弦权重，并按接收方归一化。"""

    def __init__(self, hidden_dim: int, perspectives: int = 8):
        super().__init__()
        self.perspective_weights = nn.Parameter(torch.empty(perspectives, hidden_dim))
        nn.init.xavier_uniform_(self.perspective_weights)

    def forward(self, features: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        src, dst = edge_index
        # 每个视角学习一组通道权重。只为 edge_index 的许可边算余弦，
        # 等价于在归一化之前屏蔽其余分子对。后续轮次也沿用该边表。
        weighted = features.unsqueeze(0) * self.perspective_weights.unsqueeze(1)
        normalized = F.normalize(weighted, dim=-1)
        scores = (normalized[:, src] * normalized[:, dst]).sum(dim=-1).mean(dim=0)
        scores = scores.clamp_min(0.0)

        row_sums = scores.new_zeros(features.shape[0]).index_add_(0, dst, scores)
        degrees = row_sums[dst]
        # 表示恰好为零时，余弦权重可能整行为零。恢复该行的自环，
        # 使本层仍传递自身信息，并避免做除零计算。
        safe_degrees = torch.where(degrees > 0, degrees, 1.0)
        return torch.where(degrees > 0, scores / safe_degrees, (src == dst).to(scores.dtype))


class EdgeGCNLayer(nn.Module):
    """在原标量 GCN 聚合中加一个逐通道的边条件化门。"""

    def __init__(self, hidden_dim: int, use_mmp: bool = False):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(hidden_dim, hidden_dim))
        nn.init.xavier_uniform_(self.weight)
        self.edge_projection = nn.Linear(EDGE_SIZES["ecfp_delta"], hidden_dim, bias=False)
        nn.init.zeros_(self.edge_projection.weight)
        # C / D 的可选片段投影从零开始；沿用 mmp_weight 参数名以兼容已有 C 权重。
        self.mmp_weight = nn.Parameter(torch.zeros(hidden_dim, MMP_FEATURE_SIZE)) if use_mmp else None
        # 单独归一化每个节点的通道，查询不会通过批次统计影响参考。
        self.norm = nn.LayerNorm(hidden_dim)

    def edge_gate(self, edge_attr: torch.Tensor) -> torch.Tensor:
        # 无额外属性时，零向量经过无偏置投影仍是零，门恰好等于 1。
        # 新模型初始的 P 也是全零，三组从相同的传播公式开始训练。
        if self.mmp_weight is None:
            return 1.0 + torch.tanh(self.edge_projection(edge_attr))
        delta, fragments = edge_attr.split([self.edge_projection.in_features, MMP_FEATURE_SIZE], dim=1)
        # 两份线性贡献相加，形成同一条边上的一个门。无匹配时只剩整分子差向量的贡献。
        return 1.0 + torch.tanh(self.edge_projection(delta) + F.linear(fragments, self.mmp_weight))

    def forward(
        self,
        features: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor,
        gate: torch.Tensor,
    ) -> torch.Tensor:
        src, dst = edge_index
        support = features @ self.weight
        messages = edge_weight.unsqueeze(-1) * gate * support[src]
        aggregated = torch.zeros_like(support).index_add_(0, dst, messages)
        return self.norm(aggregated)


class RelationRegressor(nn.Module):
    """标量相似度、ECFP 差值、MMP 和 MCS 各组共用的分子关系回归器。"""

    def __init__(self, embedding_dim: int, hidden_dim: int = 64, dropout: float = 0.1,
                 use_mmp: bool = False, node_fp_dim: int = 0):
        super().__init__()
        self.node_projection = nn.Linear(embedding_dim - node_fp_dim + 2, hidden_dim)
        if node_fp_dim:
            # 输入顺序为 GIN、可选的指纹、已知活性和可见标记。
            # 给新列零初值，保留旧列和后续层的初始化，第一步预测仅有浮点舍入差异。
            original = self.node_projection.weight.detach()
            extra = original.new_zeros(hidden_dim, node_fp_dim)
            self.node_projection.weight = nn.Parameter(torch.cat((original[:, :-2], extra, original[:, -2:]), dim=1))
            self.node_projection.in_features = embedding_dim + 2
        self.first_graph = WeightedCosine(hidden_dim)
        self.second_graph = WeightedCosine(hidden_dim)
        self.gcn1 = EdgeGCNLayer(hidden_dim, use_mmp)
        self.gcn2 = EdgeGCNLayer(hidden_dim, use_mmp)
        self.output_projection = nn.Linear(hidden_dim, hidden_dim)
        self.predict = nn.Linear(hidden_dim, 1)
        self.dropout = nn.Dropout(dropout)
        self.initial_graph_mix = 0.5
        self.graph_update_ratio = 0.1

    def _encode(
        self,
        initial_features: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor,
        gate1: torch.Tensor,
        gate2: torch.Tensor,
    ) -> torch.Tensor:
        first_hidden = self.gcn1(initial_features, edge_index, edge_weight, gate1)
        return self.gcn2(self.dropout(F.relu(first_hidden)), edge_index, edge_weight, gate2)

    def forward(self, graph: Episode) -> torch.Tensor:
        """预测图上每个节点的标准化活性，调用者再取 `query_rows`。"""
        initial_features = self.dropout(self.node_projection(graph.node_features))
        edge_index = graph.edge_index
        initial_weights = graph.init_edge_weight
        # 同一层两轮 GSL 都用相同的结构边，所以只投影一次边特征。
        gate1 = self.gcn1.edge_gate(graph.edge_attr)
        gate2 = self.gcn2.edge_gate(graph.edge_attr)

        first_learned = self.first_graph(initial_features, edge_index)
        first_weights = self.initial_graph_mix * initial_weights + (1.0 - self.initial_graph_mix) * first_learned
        first_hidden = self._encode(initial_features, edge_index, first_weights, gate1, gate2)

        # 第二轮用上一轮的表示学权重，再与初图和第一轮图混合。
        # 与 GSL-MPP 一样，新的编码仍以 H0 为输入，避免误把两次
        # 图升级实现成在 H1 上又叠两层传播。
        second_learned = self.second_graph(first_hidden, edge_index)
        revised_weights = self.initial_graph_mix * initial_weights + (1.0 - self.initial_graph_mix) * second_learned
        final_weights = (1.0 - self.graph_update_ratio) * first_weights + self.graph_update_ratio * revised_weights
        final_hidden = self._encode(initial_features, edge_index, final_weights, gate1, gate2)
        representation = initial_features + self.dropout(self.output_projection(final_hidden))
        return self.predict(representation).squeeze(-1)
