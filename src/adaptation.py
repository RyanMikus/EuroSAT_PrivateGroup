"""Test-time adaptation on the unlabelled Kaggle images beyond AdaBN (E23: TENT).

Parts of this code were generated with an LLM (Claude) and reviewed by the team.

TENT (Wang et al., ICLR 2021) adapts a trained model to the test images by minimising the entropy of its
predictions. Only the BatchNorm scale and shift (gamma, beta) are trained; all other weights stay frozen.
During adaptation the BatchNorm layers normalise with each batch's own statistics; afterwards the model runs in
eval mode with running statistics re-estimated on the last pass. No labels are used.

An adapted model differs from its base model only in the BatchNorm layers, so a run folder stores just those
tensors (``bn_state``, about 0.4 MB for EfficientNet-B0) next to ``base_run`` in its config.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


def bn_layers(model: nn.Module) -> list[nn.Module]:
    """All BatchNorm layers of ``model``, in module order."""
    return [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]


def tent_adapt(model: nn.Module, images: torch.Tensor, normalizer, lr: float, passes: int,
               batch_size: int = 128, seed: int = 42) -> list[float]:
    """Adapt ``model`` in place with TENT on ``images`` (raw values, on the model's device).

    - trainable: BatchNorm weight and bias only; Adam with learning rate ``lr``, no weight decay;
    - the model stays in eval mode except the BatchNorm layers (dropout and stochastic depth stay off),
      so every forward pass normalises with the batch's own statistics;
    - loss: mean softmax entropy of the batch; no augmentation;
    - ``passes`` passes over ``images`` in a new random order each (``seed``); the last incomplete batch is
      dropped, so no step runs on a tiny BatchNorm batch;
    - running statistics: reset at the start of the last pass and averaged with equal weight over its batches
      (``momentum=None``); these are used afterwards in eval mode.

    Returns the mean batch entropy of every pass. The model is left in eval mode, nothing trainable.
    """
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    bns = bn_layers(model)
    params = []
    for bn in bns:
        bn.train()
        for p in (bn.weight, bn.bias):
            if p is not None:
                p.requires_grad_(True)
                params.append(p)
    optimizer = torch.optim.Adam(params, lr=lr)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    n = len(images)
    log = []
    for k in range(passes):
        if k == passes - 1:
            for bn in bns:
                bn.reset_running_stats()
                bn.momentum = None
        order = torch.randperm(n, generator=generator).to(images.device)
        entropies = []
        for start in range(0, n - batch_size + 1, batch_size):
            logp = model(normalizer(images[order[start:start + batch_size]])).log_softmax(1)
            loss = -(logp.exp() * logp).sum(1).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            entropies.append(loss.item())
        log.append(float(np.mean(entropies)))
    model.eval()
    for p in params:
        p.requires_grad_(False)
    return log


def bn_state(model: nn.Module) -> dict:
    """The BatchNorm tensors of ``model`` (weight, bias, running statistics) as a CPU state dict."""
    names = [name for name, m in model.named_modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if any(k.startswith(n + ".") for n in names)}


def load_bn_state(model: nn.Module, state: dict) -> nn.Module:
    """Put saved BatchNorm tensors (from ``bn_state``) into ``model``; every other weight stays as it is."""
    full = model.state_dict()
    unknown = set(state) - set(full)
    if unknown:
        raise KeyError(f"not in the model: {sorted(unknown)[:5]}")
    full.update({k: v.to(full[k].device) for k, v in state.items()})
    model.load_state_dict(full)
    return model
