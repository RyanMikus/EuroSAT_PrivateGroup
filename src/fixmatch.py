"""Consistency training on the unlabelled Kaggle images (E21), after FixMatch (Sohn et al., 2020).

Parts of this code were generated with an LLM (Claude, ChatGPT or Codex) and reviewed by the team.

Every step trains on a labelled batch as usual (EuroSAT + pseudo-labels, the E09a recipe) and adds
an unlabelled batch of Kaggle images:

1. weak view: rotation/flip only; the model's prediction on it is the target (no gradient),
2. strong view: the same images with strong photometric changes, noise and cut-out patches,
3. loss: cross-entropy between the strong view's prediction and the weak view's class, only for images
   where the weak view is confident (max probability >= ``threshold``).

Unlike pseudo-labelling (E06-E16), the targets are recomputed at every step by the model being
trained, and every Kaggle image can take part once the model becomes confident on it. Labelled and
unlabelled images go through the network in one batch, so the BatchNorm statistics are learned on
both domains together.

``fit_fixmatch`` has the same inputs and outputs as ``training.fit`` (history, best state), so
``experiment.finish_run`` works unchanged.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import pandas as pd
import torch
from torch import nn

from src.training import PhotometricAugment, TrainConfig, augment, predict_proba
from src.utils import synchronize


@dataclass
class FixMatchConfig:
    """FixMatch settings: confidence threshold, loss weight, unlabelled ratio and the strong augmentation."""
    threshold: float = 0.8      # confidence needed for a Kaggle image to count (label smoothing 0.1
                                # caps typical confidences near 0.9, so the paper's 0.95 is too strict)
    weight: float = 1.0         # weight of the unlabelled loss
    ratio: int = 1              # unlabelled images per labelled image in each batch
    cutout: int = 16            # side of each cut-out square (pixels)
    n_cutout: int = 2           # cut-out squares per image
    noise: float = 0.03         # Gaussian noise (in normalised units)
    strong_photometric: dict | None = None   # PhotometricAugment for the strong view


STRONG_DEFAULT = {"contrast": (0.7, 1.7), "band_contrast": (0.8, 1.25), "brightness": (0.85, 1.15), "p": 1.0}


def cutout(x: torch.Tensor, size: int, n: int) -> torch.Tensor:
    """Set ``n`` random size x size squares of every image to 0 (the normalised mean)."""
    b, _, h, w = x.shape
    out = x.clone()
    ys = torch.randint(0, h - size + 1, (b, n), device=x.device)
    xs = torch.randint(0, w - size + 1, (b, n), device=x.device)
    rows = torch.arange(h, device=x.device).view(1, 1, h, 1)
    cols = torch.arange(w, device=x.device).view(1, 1, 1, w)
    for k in range(n):
        y0, x0 = ys[:, k].view(b, 1, 1, 1), xs[:, k].view(b, 1, 1, 1)
        mask = (rows >= y0) & (rows < y0 + size) & (cols >= x0) & (cols < x0 + size)
        out = out.masked_fill(mask, 0.0)
    return out


def fit_fixmatch(model, train_images, train_labels, unlabelled_images, val_images, val_labels, normalizer,
                 cfg: TrainConfig, fm: FixMatchConfig | None = None, monitor=None):
    """Supervised training as in ``training.fit`` plus FixMatch consistency on ``unlabelled_images``.

    Returns (history DataFrame, best state_dict); early stopping on validation accuracy.
    """
    fm = fm or FixMatchConfig()
    device = train_images.device
    sup_loss = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps_per_epoch = -(-len(train_images) // cfg.batch_size)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=cfg.lr, total_steps=cfg.epochs * steps_per_epoch, pct_start=0.15)
    weak_photo = PhotometricAugment(**cfg.photometric) if cfg.photometric else None
    strong_photo = PhotometricAugment(**(fm.strong_photometric or STRONG_DEFAULT))
    val_labels_np = val_labels.cpu().numpy()
    n_u = len(unlabelled_images)
    bu = cfg.batch_size * fm.ratio

    history, best_acc, best_state, since_best = [], -1.0, None, 0
    for epoch in range(1, cfg.epochs + 1):
        t0 = time.time()
        model.train()
        order = torch.randperm(len(train_images), device=device)
        sums = {"loss_sup": 0.0, "loss_unsup": 0.0, "mask": 0.0, "correct": 0}
        for start in range(0, len(order), cfg.batch_size):
            idx = order[start:start + cfg.batch_size]
            x_l = train_images[idx].float()
            if weak_photo is not None:
                x_l = weak_photo(x_l)
            x_l = augment(normalizer(x_l))
            y = train_labels[idx]

            u = unlabelled_images[torch.randint(0, n_u, (bu,), device=device)].float()
            x_w = augment(normalizer(u))
            x_s = augment(normalizer(strong_photo(u)))
            x_s = cutout(x_s + fm.noise * torch.randn_like(x_s), fm.cutout, fm.n_cutout)

            logits = model(torch.cat([x_l, x_w, x_s]))
            lg_l, lg_w, lg_s = logits.split([len(x_l), bu, bu])
            with torch.no_grad():
                p_w = lg_w.detach().softmax(1)
                conf, target = p_w.max(1)
                mask = (conf >= fm.threshold).float()
            loss_s = sup_loss(lg_l, y)
            loss_u = (nn.functional.cross_entropy(lg_s, target, reduction="none") * mask).mean()
            loss = loss_s + fm.weight * loss_u

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            n = len(idx)
            sums["loss_sup"] += loss_s.item() * n
            sums["loss_unsup"] += loss_u.item() * n
            sums["mask"] += mask.mean().item() * n
            sums["correct"] += (lg_l.argmax(1) == (y if y.ndim == 1 else y.argmax(1))).sum().item()

        n_train = len(train_images)
        val_prob = predict_proba(model, val_images, normalizer)
        val_loss = float(nn.functional.nll_loss(
            torch.log(torch.from_numpy(val_prob).clamp_min(1e-8)), torch.from_numpy(val_labels_np)))
        val_acc = float((val_prob.argmax(1) == val_labels_np).mean())
        row = {"epoch": epoch, "train_loss": sums["loss_sup"] / n_train, "train_acc": sums["correct"] / n_train,
               "unsup_loss": sums["loss_unsup"] / n_train, "kaggle_used": sums["mask"] / n_train,
               "val_loss": val_loss, "val_acc": val_acc, "lr": scheduler.get_last_lr()[0]}
        if monitor is not None:
            row.update(monitor(model))
        synchronize(device)
        row["seconds"] = time.time() - t0
        history.append(row)

        improved = val_acc > best_acc
        if improved:
            best_acc, since_best = val_acc, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            since_best += 1
        extra = "  ".join(f"{k} {v:.3f}" for k, v in row.items()
                          if k not in {"epoch", "train_loss", "train_acc", "val_loss", "val_acc", "lr", "seconds"}
                          and isinstance(v, float))
        print(f"epoch {epoch:2d}  train loss {row['train_loss']:.3f} acc {row['train_acc']:.3f}  "
              f"val loss {val_loss:.3f} acc {val_acc:.3f}{' *' if improved else '  '}  {extra}  "
              f"({row['seconds']:.0f}s)")
        if since_best >= cfg.patience:
            print(f"Early stop: no improvement for {cfg.patience} epochs.")
            break

    model.load_state_dict(best_state)
    return pd.DataFrame(history), best_state
