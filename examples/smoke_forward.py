"""Minimal PAGIN forward-pass smoke test."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pagin import PAGIN, build_topk_graph, lwr_physics_residual


def main() -> None:
    torch.manual_seed(2026)
    batch_size = 2
    input_len = 12
    output_len = 12
    n_nodes = 32
    n_features = 3

    adj = torch.eye(n_nodes)
    adj = adj + 0.2 * torch.rand(n_nodes, n_nodes)
    neighbor_idx, neighbor_weight = build_topk_graph(adj, top_k=8)

    model = PAGIN(
        input_len=input_len,
        output_len=output_len,
        input_features=n_features,
        num_nodes=n_nodes,
        neighbor_idx=neighbor_idx,
        neighbor_weight=neighbor_weight,
    )
    x = torch.randn(batch_size, input_len, n_nodes, n_features)
    y_hat = model(x)
    residual = lwr_physics_residual(
        y_hat,
        x,
        neighbor_idx,
        neighbor_weight,
        mean=torch.zeros(n_features),
        std=torch.ones(n_features),
        traffic_feature_count=n_features,
    )
    print({"prediction_shape": tuple(y_hat.shape), "physics_residual": float(residual)})


if __name__ == "__main__":
    main()
