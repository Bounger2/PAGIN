"""Core PAGIN components.

This package exposes the publication-safe implementation of PAGIN's core
architecture. Full training recipes and tuned experimental settings are not
included while the manuscript is under review.
"""

from .model import PAGIN, build_topk_graph, lwr_physics_residual

__all__ = ["PAGIN", "build_topk_graph", "lwr_physics_residual"]
