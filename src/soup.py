"""Model soups: one model whose weights are the average of several trained models (E08, E24).

Parts of this code were generated with an LLM (Claude, ChatGPT or Codex) and reviewed by the team.

A uniform soup (Wortsman et al., 2022) averages the weights of runs that share the architecture and the
starting point (here: the same ImageNet weights), so it costs no training and keeps the parameter count of
one member. Averaged BatchNorm statistics do not belong to the averaged weights, so they are re-measured on
EuroSAT training images before the soup is used.

``average_states`` and ``weight_distance`` are the functions defined inside the E08 notebook, moved here
unchanged (E08 keeps its own copy).
"""

from __future__ import annotations

import numpy as np
import torch

from src.training import adapt_batchnorm


def average_states(states: list[dict]) -> dict:
    """Average of state_dicts: floating-point tensors averaged, integer counters from the first."""
    return {k: (torch.stack([s[k].float() for s in states]).mean(0).to(v.dtype) if v.dtype.is_floating_point
                else v.clone()) for k, v in states[0].items()}


def weight_distance(states: dict, a: str, b: str) -> float:
    """Relative distance between two members' weights: ||w_a - w_b|| / ||w_a|| over the learned tensors
    (BatchNorm running statistics excluded). Members of a working soup are close (E08: about 0.08)."""
    keys = [k for k, v in states[a].items() if v.dtype.is_floating_point and "running" not in k]
    num = sum(((states[a][k] - states[b][k]) ** 2).sum() for k in keys)
    return float(torch.sqrt(num / sum((states[a][k] ** 2).sum() for k in keys)))


def bn_remeasure_indices(n_train: int, n_images: int = 8000, seed: int = 42) -> np.ndarray:
    """The EuroSAT training images used to re-measure a soup's BatchNorm statistics (random, seeded as in E08)."""
    return np.random.default_rng(seed).choice(n_train, n_images, replace=False)


def remeasure_batchnorm(model, images: torch.Tensor, normalizer, seed: int = 42) -> None:
    """Re-measure the BatchNorm statistics of ``model`` (in place) on ``images`` (raw values), as E08 does.

    The batch order of ``adapt_batchnorm`` is seeded, so the result is reproducible.
    """
    torch.manual_seed(seed)
    adapt_batchnorm(model, images, normalizer)
