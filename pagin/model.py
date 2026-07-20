"""PAGIN core model.

PAGIN combines local graph message passing, adaptive long-range attention and
a lightweight traffic-flow physics residual. The file intentionally contains
only the core architectural details; dataset-specific training schedules and
paper-tuned settings are omitted while the manuscript is under review.
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def build_topk_graph(adj: torch.Tensor, top_k: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Convert a dense adjacency matrix into row-normalized top-k neighbors."""
    adj = adj.float()
    n_nodes = adj.shape[0]
    k = min(max(1, int(top_k)), n_nodes)
    values, indices = torch.topk(adj, k=k, dim=1)
    values = values / (values.sum(dim=1, keepdim=True) + 1e-6)
    return indices.long(), values.float()


class TopKGraphAttention(nn.Module):
    """Local adaptive graph attention over sparse physical neighbors."""

    def __init__(
        self,
        hidden_dim: int,
        neighbor_idx: torch.Tensor,
        neighbor_weight: torch.Tensor,
        dropout: float = 0.1,
        dynamic_edge_weight: float = 0.5,
    ) -> None:
        super().__init__()
        self.register_buffer("neighbor_idx", neighbor_idx)
        self.register_buffer("neighbor_weight", neighbor_weight)
        self.dynamic_edge_weight = float(dynamic_edge_weight)
        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.edge_gate = nn.Linear(hidden_dim, 1)
        self.static_edge_bias = nn.Parameter(torch.zeros(neighbor_idx.shape[1]))
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # h: [batch, nodes, hidden]
        batch_size, n_nodes, hidden_dim = h.shape
        k_num = self.neighbor_idx.shape[1]
        neigh = h[:, self.neighbor_idx.reshape(-1), :].reshape(batch_size, n_nodes, k_num, hidden_dim)
        query = self.q_proj(h).unsqueeze(2)
        key = self.k_proj(neigh)
        value = self.v_proj(neigh)

        scores = (query * key).sum(dim=-1) / (hidden_dim ** 0.5)
        scores = scores + self.dynamic_edge_weight * self.edge_gate(torch.tanh(query + key)).squeeze(-1)
        scores = scores + self.static_edge_bias.view(1, 1, k_num)
        scores = scores + torch.log(self.neighbor_weight.clamp_min(1e-6)).unsqueeze(0)

        attn = torch.softmax(scores, dim=-1)
        message = torch.sum(attn.unsqueeze(-1) * value, dim=2)
        return self.norm(h + self.dropout(self.out_proj(message)))


class DynamicLandmarkAttention(nn.Module):
    """Linear-cost global attention through data-driven landmarks."""

    def __init__(
        self,
        hidden_dim: int,
        landmark_size: int = 64,
        num_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        heads = max(1, min(int(num_heads), hidden_dim))
        while hidden_dim % heads != 0 and heads > 1:
            heads -= 1
        self.num_heads = heads
        self.head_dim = hidden_dim // heads
        self.seed = nn.Parameter(torch.randn(landmark_size, hidden_dim) * 0.02)
        self.assign_proj = nn.Linear(hidden_dim, hidden_dim)
        self.landmark_value = nn.Linear(hidden_dim, hidden_dim)
        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Sigmoid(),
        )
        self.res_scale = nn.Parameter(torch.tensor(0.5))
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # h: [batch, nodes, hidden]
        batch_size, n_nodes, hidden_dim = h.shape
        assign_score = torch.matmul(self.assign_proj(h), self.seed.t()) / (hidden_dim ** 0.5)
        assign = torch.softmax(assign_score, dim=1)
        landmarks = torch.einsum("bnm,bnd->bmd", assign, self.landmark_value(h))
        landmarks = landmarks + self.seed.unsqueeze(0)

        query = self.q_proj(h).view(batch_size, n_nodes, self.num_heads, self.head_dim).transpose(1, 2)
        key = self.k_proj(landmarks).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        value = self.v_proj(landmarks).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)

        attn = torch.softmax(torch.matmul(query, key.transpose(-1, -2)) / (self.head_dim ** 0.5), dim=-1)
        context = torch.matmul(attn, value).transpose(1, 2).reshape(batch_size, n_nodes, hidden_dim)
        gate = self.gate(torch.cat([h, context], dim=-1))
        update = self.out_proj(context) * gate * torch.sigmoid(self.res_scale)
        return self.norm(h + self.dropout(update))


class HorizonSelfAttention(nn.Module):
    """Attention across the multi-step prediction horizon."""

    def __init__(self, hidden_dim: int, num_heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        heads = max(1, min(int(num_heads), hidden_dim))
        while hidden_dim % heads != 0 and heads > 1:
            heads -= 1
        self.attn = nn.MultiheadAttention(hidden_dim, heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # h: [batch, nodes, horizon, hidden]
        batch_size, n_nodes, horizon, hidden_dim = h.shape
        flat = h.reshape(batch_size * n_nodes, horizon, hidden_dim)
        attn_out, _ = self.attn(flat, flat, flat, need_weights=False)
        flat = self.norm1(flat + self.dropout(attn_out))
        flat = self.norm2(flat + self.dropout(self.ffn(flat)))
        return flat.reshape(batch_size, n_nodes, horizon, hidden_dim)


class PAGIN(nn.Module):
    """Physics-Attentive Graph Inference Network for traffic forecasting."""

    def __init__(
        self,
        input_len: int,
        output_len: int,
        input_features: int,
        num_nodes: int,
        neighbor_idx: torch.Tensor,
        neighbor_weight: torch.Tensor,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.1,
        landmark_size: int = 64,
        long_range_heads: int = 4,
        temporal_attn_layers: int = 1,
        temporal_attn_heads: int = 4,
        horizon_layers: int = 1,
        horizon_heads: int = 4,
        dynamic_edge_weight: float = 0.5,
    ) -> None:
        super().__init__()
        self.input_len = int(input_len)
        self.output_len = int(output_len)
        self.target_feature = 0
        self.input_proj = nn.Linear(input_features, hidden_dim)
        self.target_proj = nn.Linear(1, hidden_dim)
        self.last_proj = nn.Linear(input_features, hidden_dim)
        self.node_emb = nn.Parameter(torch.randn(num_nodes, hidden_dim) * 0.02)
        self.time_emb = nn.Parameter(torch.randn(input_len, hidden_dim) * 0.02)
        self.horizon_emb = nn.Parameter(torch.randn(output_len, hidden_dim) * 0.02)

        self.temporal_layers = nn.ModuleList(
            [HorizonSelfAttention(hidden_dim, temporal_attn_heads, dropout) for _ in range(temporal_attn_layers)]
        )
        self.temporal_convs = nn.ModuleList(
            [nn.Conv1d(hidden_dim, hidden_dim, kernel_size=k, padding=k // 2) for k in (3, 5)]
        )
        self.temporal_score = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.Tanh(), nn.Linear(hidden_dim, 1))

        self.graph_layers = nn.ModuleList(
            [
                TopKGraphAttention(
                    hidden_dim,
                    neighbor_idx,
                    neighbor_weight,
                    dropout=dropout,
                    dynamic_edge_weight=dynamic_edge_weight,
                )
                for _ in range(max(1, num_layers))
            ]
        )
        self.long_range_layers = nn.ModuleList(
            [
                DynamicLandmarkAttention(
                    hidden_dim,
                    landmark_size=landmark_size,
                    num_heads=long_range_heads,
                    dropout=dropout,
                )
                for _ in range(max(1, num_layers))
            ]
        )
        self.ffn = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.horizon_layers = nn.ModuleList(
            [HorizonSelfAttention(hidden_dim, horizon_heads, dropout) for _ in range(horizon_layers)]
        )
        self.delta_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.base_gate = nn.Parameter(torch.full((output_len,), 4.0))
        self.trend_gate = nn.Parameter(torch.linspace(0.15, 0.60, output_len))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch, input_len, nodes, features]
        batch_size, input_len, n_nodes, _ = x.shape
        h = self.input_proj(x)
        h = h + self.target_proj(x[..., self.target_feature : self.target_feature + 1])
        h = h + self.time_emb.view(1, self.input_len, 1, -1)
        h = h + self.node_emb.view(1, 1, n_nodes, -1)

        if self.temporal_layers:
            seq = h.permute(0, 2, 1, 3)
            for layer in self.temporal_layers:
                seq = layer(seq)
            h = seq.permute(0, 2, 1, 3)

        score = self.temporal_score(h).squeeze(-1).permute(0, 2, 1)
        attn = torch.softmax(score, dim=-1)
        pooled = torch.sum(attn.unsqueeze(-1) * h.permute(0, 2, 1, 3), dim=2)

        conv_in = h.permute(0, 2, 3, 1).reshape(batch_size * n_nodes, h.shape[-1], input_len)
        multi_scale = torch.stack(
            [F.gelu(conv(conv_in)).mean(dim=-1).reshape(batch_size, n_nodes, -1) for conv in self.temporal_convs],
            dim=0,
        ).mean(dim=0)

        node_state = pooled + multi_scale + self.last_proj(x[:, -1]) + self.node_emb.unsqueeze(0)
        for local_graph, global_attn in zip(self.graph_layers, self.long_range_layers):
            node_state = local_graph(node_state)
            node_state = global_attn(node_state)
        node_state = node_state + self.ffn(node_state)

        horizon_state = node_state.unsqueeze(2) + self.horizon_emb.view(1, 1, self.output_len, -1)
        for layer in self.horizon_layers:
            horizon_state = layer(horizon_state)

        last_target = x[:, -1, :, self.target_feature].unsqueeze(-1)
        if self.input_len >= 2:
            trend = (x[:, -1, :, self.target_feature] - x[:, -2, :, self.target_feature]).unsqueeze(-1)
        else:
            trend = torch.zeros_like(last_target)
        base = last_target * torch.sigmoid(self.base_gate).view(1, 1, -1)
        trend_base = trend * self.trend_gate.view(1, 1, -1)
        delta = self.delta_head(horizon_state).squeeze(-1)
        return base + trend_base + delta


def lwr_physics_residual(
    pred_norm: torch.Tensor,
    x_norm: torch.Tensor,
    neighbor_idx: torch.Tensor,
    neighbor_weight: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    target_feature: int = 0,
    occupancy_feature: int = 1,
    speed_feature: int = 2,
    fd_weight: float = 0.05,
    temporal_smooth_weight: float = 0.02,
    traffic_feature_count: int = 1,
) -> torch.Tensor:
    """Lightweight LWR-style residual used as an auxiliary regularizer."""
    q_pred = pred_norm * std[target_feature] + mean[target_feature]
    q_last = x_norm[:, -1, :, target_feature] * std[target_feature] + mean[target_feature]
    q_prev = torch.cat([q_last.unsqueeze(-1), q_pred[:, :, :-1]], dim=-1)
    dq_dt = (q_pred - q_prev) / 100.0

    neigh_q = q_pred[:, neighbor_idx.reshape(-1), :].reshape(
        q_pred.shape[0], q_pred.shape[1], neighbor_idx.shape[1], q_pred.shape[2]
    )
    neighbor_q = torch.sum(neigh_q * neighbor_weight.unsqueeze(0).unsqueeze(-1), dim=2)
    dq_dx = (q_pred - neighbor_q) / 100.0
    continuity = torch.mean(torch.abs(dq_dt + dq_dx))

    if traffic_feature_count >= 3:
        occ = x_norm[:, -1, :, occupancy_feature] * std[occupancy_feature] + mean[occupancy_feature]
        speed = x_norm[:, -1, :, speed_feature] * std[speed_feature] + mean[speed_feature]
        rho = torch.clamp(occ / 100.0, min=0.0, max=1.0)
        free_speed = torch.quantile(torch.clamp(speed.detach(), min=0.0), 0.95).clamp(min=1.0)
        q_fd = (rho * free_speed * (1.0 - rho)).unsqueeze(-1)
        fd_loss = F.smooth_l1_loss(q_pred / 100.0, q_fd.expand_as(q_pred))
    else:
        fd_loss = pred_norm.new_tensor(0.0)

    spatial_smooth = torch.mean(torch.abs(dq_dx))
    if pred_norm.shape[-1] > 2:
        second_diff = pred_norm[:, :, 2:] - 2.0 * pred_norm[:, :, 1:-1] + pred_norm[:, :, :-2]
        temporal_smooth = torch.mean(torch.abs(second_diff))
    else:
        temporal_smooth = pred_norm.new_tensor(0.0)
    return continuity + fd_weight * fd_loss + 0.1 * spatial_smooth + temporal_smooth_weight * temporal_smooth
