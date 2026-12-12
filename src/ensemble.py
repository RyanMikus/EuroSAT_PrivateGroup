"""Prediction ensembles: equal-weight averages of several saved models' probabilities (E15, E16, E27, E29).

Parts of this code were generated with an LLM (Claude) and reviewed by the team.

The rule is the one of the E15 notebook (cell 7) and ``scripts/make_ensemble.py``: every member predicts the
8 views (4 rotations x horizontal flip) of every image with its own bands, input layer and normaliser
(``load_run``), the member views are averaged with equal weight, then the views are averaged, then argmax.
Because both steps are plain means, this equals the equal-weight mean of the members' TTA probabilities
(checked in E28: 0 of 4,232 labels differ for E15d, largest probability difference 1.8e-7). No AdaBN is applied
here; members that use it are AdaBN run folders themselves.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from src.data import PROJECT_ROOT, TEST_BANDS
from src.training import load_run, predict_views


def member_views(runs: list[str], images: torch.Tensor, device) -> dict[str, np.ndarray]:
    """8-view probabilities (8, N, 10) of every member run on ``images`` (raw values, all of ``TEST_BANDS``).

    Each member picks its own bands from ``images`` and uses its own normaliser and input layer.
    """
    views = {}
    for run in runs:
        model, normalizer, config = load_run(PROJECT_ROOT / run, device)
        idx = torch.tensor([TEST_BANDS.index(b) for b in config["bands"]], device=images.device)
        views[run] = predict_views(model, images[:, idx], normalizer)
        del model
        if getattr(device, "type", str(device)) == "mps":
            torch.mps.empty_cache()
    return views


def ensemble_views(views: list[np.ndarray]) -> np.ndarray:
    """Equal-weight mean of member views (each (8, N, 10)); returns (8, N, 10). ``.mean(0)`` gives the probabilities."""
    return np.mean(views, axis=0)


def ensemble_probabilities(runs: list[str], images: torch.Tensor, device) -> np.ndarray:
    """Equal-weight ensemble probabilities (N, 10) of saved runs, the E15 rule."""
    return ensemble_views(list(member_views(runs, images, device).values())).mean(0)


def ensemble_members(ensemble_run: str | Path) -> list[str]:
    """Member run folders recorded in an ensemble folder's config.json."""
    import json
    return json.loads((PROJECT_ROOT / ensemble_run / "config.json").read_text())["members"]
