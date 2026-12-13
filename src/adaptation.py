"""Test-time adaptation on the unlabelled Kaggle images beyond AdaBN (E23: TENT).

Parts of this code were generated with an LLM (Claude, ChatGPT or Codex) and reviewed by the team.

TENT (Wang et al., ICLR 2021) adapts a trained model to the test images by minimising the entropy of its
predictions. Only the BatchNorm scale and shift (gamma, beta) are trained; all other weights stay frozen.
During adaptation the BatchNorm layers normalise with each batch's own statistics; afterwards the model runs in
eval mode with running statistics re-estimated on the last pass. No labels are used.

An adapted model differs from its base model only in the BatchNorm layers, so a run folder stores just those
tensors (``bn_state``, about 0.4 MB for EfficientNet-B0) next to ``base_run`` in its config.

Layer-wise AdaBN (E25): ``adapt_batchnorm_layers`` is ``src.training.adapt_batchnorm`` restricted to a set of
BatchNorm layers; the others keep their saved statistics. ``bn_layer_groups`` splits EfficientNet-B0's BatchNorm
layers by depth and ``bn_input_shift`` measures, per layer, how far the test images' activations are from the
saved statistics.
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


# ----------------------------------------------------------------------------
# Layer-wise AdaBN (E25)
# ----------------------------------------------------------------------------

def bn_named(model: nn.Module) -> list[tuple[str, nn.Module]]:
    """(name, layer) of every BatchNorm layer of ``model``, in module order."""
    return [(n, m) for n, m in model.named_modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]


def bn_layer_groups(model: nn.Module) -> dict[str, tuple[str, str]]:
    """BatchNorm layer name -> (depth group, block) for torchvision's EfficientNet-B0 (49 BatchNorm layers).

    The 16 MBConv blocks are split into thirds (``np.array_split``: 6, 5, 5 blocks). Groups: ``"early"`` = stem +
    first third, ``"middle"`` = second third, ``"late"`` = last third + head (18 / 15 / 16 BatchNorm layers).
    """
    names = [n for n, _ in bn_named(model)]
    block_of = {}
    for n in names:
        p = n.split(".")
        block_of[n] = "stem" if p[1] == "0" else "head" if p[1] == "8" else f"{p[1]}.{p[2]}"
    blocks = list(dict.fromkeys(b for b in block_of.values() if b not in ("stem", "head")))
    assert len(blocks) == 16, f"expected EfficientNet-B0's 16 MBConv blocks, found {len(blocks)}"
    group_of_block = {"stem": "early", "head": "late"}
    for g, idx in zip(["early", "middle", "late"], np.array_split(np.arange(16), 3)):
        for i in idx:
            group_of_block[blocks[i]] = g
    return {n: (group_of_block[block_of[n]], block_of[n]) for n in names}


@torch.no_grad()
def adapt_batchnorm_layers(model: nn.Module, images: torch.Tensor, normalizer, layers: set[str],
                           batch_size: int = 256, seed: int | None = None) -> nn.Module:
    """``src.training.adapt_batchnorm`` restricted to the BatchNorm layers named in ``layers`` (changes ``model``).

    Only those layers reset their statistics and re-estimate them as an equal-weight average over all batches
    (``momentum=None``); every other BatchNorm layer stays in eval mode with its saved statistics, so it passes
    activations exactly as in the unadapted network. With all layers this is ``adapt_batchnorm``. ``seed`` seeds
    the random batch order (``torch.manual_seed``); ``None`` leaves it to the global random state, as
    ``adapt_batchnorm`` does. Batch order changes the statistics slightly (float32 sums), so an unseeded AdaBN can
    differ from a rebuild in a few labels.
    """
    from src.training import _forward

    named = dict(bn_named(model))
    unknown = set(layers) - set(named)
    if unknown:
        raise KeyError(f"not BatchNorm layers of the model: {sorted(unknown)[:5]}")
    model.eval()
    if not layers:
        return model
    for n in layers:
        named[n].reset_running_stats()
        named[n].momentum = None
        named[n].train()
    if seed is not None:
        torch.manual_seed(seed)
    order = torch.randperm(len(images), device=images.device)
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        _forward(model, normalizer(images[idx]), None)
    model.eval()
    return model


@torch.no_grad()
def bn_input_shift(model: nn.Module, normalizer, images: torch.Tensor, batch_size: int = 256):
    """How far ``images`` move each BatchNorm layer's input away from its saved statistics (model in eval mode).

    Per layer, the input's per-channel mean and variance over ``images`` are compared with the saved running
    statistics: ``mean_shift`` = mean over channels of |mean - saved mean| / saved std, ``std_log_ratio`` = mean over
    channels of |log(std / saved std)|. Per-batch sums in float32 on the device, accumulated in float64 on the CPU.
    Returns a DataFrame with one row per layer (``layer``, ``depth`` = position from input to output).
    """
    import pandas as pd

    model.eval()
    acc, hooks = {}, []
    for n, bn in bn_named(model):
        def hook(mod, inp, n=n):
            """Forward pre-hook: add the input's per-channel sum, sum of squares and pixel count for layer ``n``."""
            x = inp[0].float()
            a = acc.setdefault(n, [0, 0, 0])
            a[0] += x.sum((0, 2, 3)).cpu().double()
            a[1] += (x * x).sum((0, 2, 3)).cpu().double()
            a[2] += x.shape[0] * x.shape[2] * x.shape[3]
        hooks.append(bn.register_forward_pre_hook(hook))
    for start in range(0, len(images), batch_size):
        model(normalizer(images[start:start + batch_size]))
    for h in hooks:
        h.remove()
    rows = []
    for i, (n, bn) in enumerate(bn_named(model)):
        s, ss, c = acc[n]
        mu, var = s / c, ss / c - (s / c) ** 2
        sd = torch.sqrt(bn.running_var.cpu().double() + bn.eps)
        rows.append({"layer": n, "depth": i,
                     "mean_shift": float(((mu - bn.running_mean.cpu().double()).abs() / sd).mean()),
                     "std_log_ratio": float(torch.log(torch.sqrt(var.clamp_min(0) + bn.eps) / sd).abs().mean())})
    return pd.DataFrame(rows)
