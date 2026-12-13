"""Knowledge distillation on the unlabelled Kaggle images (E26, E29), after Hinton et al. (2015).

Parts of this code were generated with an LLM (Claude, ChatGPT or Codex) and reviewed by the team.

A student network learns from two sources in every batch:

1. EuroSAT training images with their labels: cross-entropy with label smoothing, as in ``training.fit``,
2. Kaggle images with a teacher's probabilities as soft targets: ``T^2 * KL(teacher_T || student_T)``,
   where both distributions are softened with the temperature ``T``.

The two sums are divided by the batch size, so a Kaggle image and a EuroSAT image weigh the same.
Unlike pseudo-labelling (E06-E16), every Kaggle image is used (no confidence or view-agreement
filter), and the student sees the teacher's full distribution, including how unsure it is.

``fit_distillation`` mirrors ``training.fit`` (AdamW, one-cycle schedule with ``pct_start=0.15``,
photometric augmentation -> normaliser -> rotations/flips, early stopping on validation accuracy)
and returns the same (history, best state), so ``experiment.finish_run`` works unchanged.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from src.training import PhotometricAugment, TrainConfig, augment, predict_proba
from src.utils import synchronize


def soften(prob: np.ndarray, temperature: float) -> torch.Tensor:
    """Teacher probabilities at temperature ``T``: ``softmax(log p / T)``, row by row.

    ``prob`` (N, 10) are ordinary probabilities (e.g. a teacher's 8-view TTA average). Higher ``T``
    spreads the probability over more classes; ``T = 1`` returns ``prob`` unchanged.
    """
    log_t = np.log(np.clip(prob, 1e-8, 1)) / temperature
    soft = torch.from_numpy(np.exp(log_t - log_t.max(1, keepdims=True))).float()
    return soft / soft.sum(1, keepdim=True)


def distillation_loss(student_logits: torch.Tensor, teacher_soft: torch.Tensor, temperature: float) -> torch.Tensor:
    """Summed ``T^2 * KL(teacher_T || student_T)`` over the images of a batch.

    ``teacher_soft`` comes from ``soften`` (already at temperature ``T``). The factor ``T^2`` keeps the
    gradient size comparable to the cross-entropy term when ``T`` changes (Hinton et al., 2015).
    """
    log_s = F.log_softmax(student_logits / temperature, dim=1)
    return temperature * temperature * (teacher_soft * (torch.log(teacher_soft.clamp_min(1e-12)) - log_s)).sum()


def fit_distillation(model, data, teacher_prob: np.ndarray, normalizer, cfg: TrainConfig, temperature: float,
                     kaggle_per_epoch: int, monitor=None):
    """Train ``model`` on EuroSAT labels + a teacher's soft targets on all Kaggle images.

    ``data`` is an ``experiment.ExperimentData`` (EuroSAT training/validation images, Kaggle images).
    ``teacher_prob`` (N_kaggle, 10): the teacher's probabilities, in the order of ``data.kg_images``.
    Every epoch uses all EuroSAT training images plus ``kaggle_per_epoch`` Kaggle draws: every Kaggle
    image once, the rest a random subset (E26: 2 x 2,948 = 5,896, the share of Kaggle images in E10a).
    ``monitor(model) -> dict`` is called after every epoch, as in ``training.fit``.

    Returns (history DataFrame, best state_dict); the model is left at the best epoch. History columns:
    those of ``training.fit`` (``train_acc`` = accuracy on the EuroSAT images) plus ``train_ce_eurosat``,
    ``train_kl_kaggle`` (mean loss terms per image) and ``train_agree_teacher_kaggle`` (share of Kaggle
    draws where the student's class equals the teacher's).
    """
    device = data.tr_images.device
    teacher_soft = soften(teacher_prob, temperature).to(device)
    n_eu, n_kg = len(data.tr_images), len(data.kg_images)
    assert teacher_soft.shape == (n_kg, 10) and kaggle_per_epoch >= n_kg
    n_epoch = n_eu + kaggle_per_epoch
    steps_per_epoch = -(-n_epoch // cfg.batch_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=cfg.lr,
                                                    total_steps=cfg.epochs * steps_per_epoch, pct_start=0.15)
    photometric = PhotometricAugment(**cfg.photometric) if cfg.photometric else None
    val_labels_np = data.va_labels.cpu().numpy()
    print(f"Per epoch: {n_eu:,} EuroSAT + {kaggle_per_epoch:,} Kaggle draws "
          f"({kaggle_per_epoch / n_epoch:.1%} Kaggle) = {steps_per_epoch} steps, T = {temperature}")

    history, best_acc, best_state, since_best = [], -1.0, None, 0
    for epoch in range(1, cfg.epochs + 1):
        t0 = time.time()
        model.train()
        kg_draw = torch.cat([torch.randperm(n_kg, device=device),
                             torch.randperm(n_kg, device=device)[:kaggle_per_epoch - n_kg]])
        images = torch.cat([data.tr_images, data.kg_images[kg_draw]])
        labels = torch.cat([data.tr_labels,
                            torch.full((kaggle_per_epoch,), -1, device=device, dtype=data.tr_labels.dtype)])
        targets = teacher_soft[kg_draw]
        order = torch.randperm(n_epoch, device=device)
        sums = {"loss": 0.0, "ce": 0.0, "kl": 0.0, "eu_correct": 0, "kg_teacher_agree": 0}
        for start in range(0, n_epoch, cfg.batch_size):
            idx = order[start:start + cfg.batch_size]
            x = images[idx].float()
            if photometric is not None:
                x = photometric(x)
            x = normalizer(x)
            if cfg.augment:
                x = augment(x)
            logits = model(x)
            is_kg = idx >= n_eu
            eu = ~is_kg
            ce = F.cross_entropy(logits[eu], labels[idx][eu], label_smoothing=cfg.label_smoothing, reduction="sum")
            t = targets[idx[is_kg] - n_eu]
            kl = distillation_loss(logits[is_kg], t, temperature)
            loss = (ce + kl) / len(idx)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            sums["loss"] += loss.item() * len(idx)
            sums["ce"] += ce.item()
            sums["kl"] += kl.item()
            sums["eu_correct"] += (logits[eu].argmax(1) == labels[idx][eu]).sum().item()
            sums["kg_teacher_agree"] += (logits[is_kg].argmax(1) == t.argmax(1)).sum().item()
        del images, labels, targets
        val_prob = predict_proba(model, data.va_images, normalizer)
        val_loss = float(F.nll_loss(torch.log(torch.from_numpy(val_prob).clamp_min(1e-8)),
                                    torch.from_numpy(val_labels_np)))
        val_acc = float((val_prob.argmax(1) == val_labels_np).mean())
        row = {"epoch": epoch, "train_loss": sums["loss"] / n_epoch, "train_acc": sums["eu_correct"] / n_eu,
               "val_loss": val_loss, "val_acc": val_acc, "lr": scheduler.get_last_lr()[0]}
        if monitor is not None:
            row.update(monitor(model))
        row.update({"train_ce_eurosat": sums["ce"] / n_eu, "train_kl_kaggle": sums["kl"] / kaggle_per_epoch,
                    "train_agree_teacher_kaggle": sums["kg_teacher_agree"] / kaggle_per_epoch})
        synchronize(device)
        row["seconds"] = time.time() - t0
        history.append(row)
        improved = val_acc > best_acc
        if improved:
            best_acc, since_best = val_acc, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            since_best += 1
        print(f"epoch {epoch:2d}  train loss {row['train_loss']:.3f} (CE {row['train_ce_eurosat']:.3f}, "
              f"KL {row['train_kl_kaggle']:.3f})  acc {row['train_acc']:.3f}  teacher-agree "
              f"{row['train_agree_teacher_kaggle']:.3f}  val loss {val_loss:.3f} acc {val_acc:.3f}"
              f"{' *' if improved else '  '}  kg_conf {row.get('kg_conf', float('nan')):.3f}  ({row['seconds']:.0f}s)")
        if since_best >= cfg.patience:
            print(f"Early stop: no improvement for {cfg.patience} epochs.")
            break

    model.load_state_dict(best_state)
    return pd.DataFrame(history), best_state
