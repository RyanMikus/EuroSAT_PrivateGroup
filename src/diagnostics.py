"""Image content features and Kaggle-similarity weights (E30 remaining errors, E31 similarity weighting).

Parts of this code were generated with an LLM (Claude, ChatGPT or Codex) and reviewed by the team.

``image_features`` describes each image by a few numbers that do not depend on overall brightness (NDVI mean and
spread, share of bare pixels, NDMI, NIR texture) plus brightness and per-band means. It was copied in three scratch
scripts and in ``notebooks/data/08_vegetation_shift`` (cell 12); this is the one shared copy.

``similarity_weights`` fits logistic regressions that separate EuroSAT training images from Kaggle images on those
features and turns the predicted probability into an importance weight p/(1-p) for every EuroSAT image (E31).
``expected_calibration_error`` measures how well a model's confidence matches its accuracy (E25).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data import CLASSES, TEST_BANDS, band_index

# The five brightness-independent features used by E31 (E30 part 3).
SIMILARITY_FEATURES = ["NDVI", "NDVI pixel std", "bare pixels", "NDMI", "NIR edges"]


def image_features(images: np.ndarray) -> pd.DataFrame:
    """Per-image content features of 12-band images in ``TEST_BANDS`` order, shape (N, 12, H, W).

    Columns: ``NDVI`` (mean of (B08-B04)/(B08+B04)), ``NDVI pixel std`` (its spread within the image), ``bare
    pixels`` (share of pixels with NDVI < 0.3), ``NDMI`` (mean of (B08-B11)/(B08+B11)), ``NIR edges`` (mean absolute
    difference between neighbouring B08 pixels, divided by the mean B08, so it does not depend on brightness),
    ``brightness`` (mean over all bands and pixels) and the mean of every band. Each image is computed on its own,
    so the result does not depend on how the images are split into chunks.
    """
    X = images.astype(np.float32)
    b = lambda name: X[:, band_index(name)]
    ratio = lambda a, c: (a - c) / (a + c + 1e-6)
    ndvi = ratio(b("B08"), b("B04"))
    nir = b("B08")
    edges = np.abs(np.diff(nir, axis=2)).mean((1, 2)) + np.abs(np.diff(nir, axis=1)).mean((1, 2))
    f = {"NDVI": ndvi.mean((1, 2)), "NDVI pixel std": ndvi.std((1, 2)), "bare pixels": (ndvi < 0.3).mean((1, 2)),
         "NDMI": ratio(b("B08"), b("B11")).mean((1, 2)), "NIR edges": edges / (nir.mean((1, 2)) + 1e-6),
         "brightness": X.mean((1, 2, 3))}
    f.update({bd: b(bd).mean((1, 2)) for bd in TEST_BANDS})
    return pd.DataFrame(f)


def image_features_chunked(images: np.ndarray, chunk: int = 2000) -> pd.DataFrame:
    """``image_features`` in chunks of ``chunk`` images, to keep the float32 copy small."""
    return pd.concat([image_features(np.asarray(images[s:s + chunk])) for s in range(0, len(images), chunk)],
                     ignore_index=True)


def rgb_fixed_stretch(image: np.ndarray, scale: float = 1500.0, gamma: float = 0.8) -> np.ndarray:
    """RGB view (H, W, 3) of one 12-band image: B04/B03/B02 divided by a fixed ``scale``, clipped, gamma ``gamma``.

    The same stretch for every image (as ``notebooks/data/08_vegetation_shift`` cell 10), so brightness differences
    between images stay visible in contact sheets.
    """
    img = np.stack([image[band_index(b)] for b in ["B04", "B03", "B02"]], -1).astype(np.float32)
    return np.clip(img / scale, 0, 1) ** gamma


def _odds_model(X: np.ndarray, d: np.ndarray, cv_seed: int):
    """Standardised logistic regression (balanced classes) on X -> d, its 5-fold CV AUC and the fitted model."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    clf = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000))
    auc = cross_val_score(clf, X, d, cv=StratifiedKFold(5, shuffle=True, random_state=cv_seed), scoring="roc_auc")
    clf.fit(X, d)
    return clf, auc


def similarity_weights(F_eurosat: pd.DataFrame, y_eurosat: np.ndarray, F_kaggle: pd.DataFrame,
                       y_kaggle: np.ndarray | None = None, features: list[str] = SIMILARITY_FEATURES,
                       clip: tuple[float, float] = (0.2, 5.0), cv_seed: int = 42):
    """Kaggle-similarity weight of every EuroSAT training image (E31).

    A logistic regression (standardised features, ``class_weight="balanced"``) separates EuroSAT images (0) from
    Kaggle images (1) on ``features``. The weight of a EuroSAT image is the odds p/(1-p) of being a Kaggle image,
    clipped to ``clip`` and then divided by its class's mean, so every class keeps mean weight 1 (class balance
    unchanged).

    - ``y_kaggle=None`` (E31a, pooled): one model, all EuroSAT training images vs all Kaggle images.
    - ``y_kaggle`` given (E31b, per class): one model per class c, EuroSAT images of class c vs the Kaggle images
      labelled c (E31b: E15d's class, only where E15d's confidence is at least 0.9; filter before calling).

    Returns ``(weights, odds, models)``: weights and raw odds aligned with ``F_eurosat``, and a DataFrame with one row
    per model (``"all"`` or the class name): sizes, mean and SD of the 5-fold CV AUC, and the coefficients per SD.
    """
    y_eurosat = np.asarray(y_eurosat)
    odds = np.empty(len(F_eurosat))
    groups = ([("all", np.ones(len(F_eurosat), bool), np.ones(len(F_kaggle), bool))] if y_kaggle is None else
              [(name, y_eurosat == c, np.asarray(y_kaggle) == c) for c, name in enumerate(CLASSES)])
    models = []
    for name, me, mk in groups:
        e, k = F_eurosat.loc[me, features].values, F_kaggle.loc[mk, features].values
        clf, auc = _odds_model(np.r_[e, k], np.r_[np.zeros(len(e)), np.ones(len(k))], cv_seed)
        p = clf.predict_proba(e)[:, 1]
        odds[me] = p / (1 - p)
        models.append({"model": name, "n EuroSAT": int(len(e)), "n Kaggle": int(len(k)), "CV AUC": auc.mean(),
                       "CV AUC sd": auc.std(), **dict(zip(features, clf[-1].coef_[0]))})
    w_clip = np.clip(odds, *clip)
    weights = np.empty_like(w_clip)
    for c in range(len(CLASSES)):
        m = y_eurosat == c
        weights[m] = w_clip[m] / w_clip[m].mean()
    return weights, odds, pd.DataFrame(models).set_index("model")


def expected_calibration_error(confidence: np.ndarray, correct: np.ndarray, n_bins: int = 15):
    """Expected calibration error with ``n_bins`` equal-width confidence bins (E25).

    ECE = sum over bins of (share of images in the bin) * |accuracy - mean confidence| in the bin. Returns
    ``(ece, bins)``; ``bins`` has one row per non-empty bin (``bin``, ``lo``, ``hi``, ``n``, ``acc``, ``conf``),
    for a reliability diagram.
    """
    edges = np.linspace(0, 1, n_bins + 1)
    b = np.clip(np.digitize(confidence, edges[1:-1]), 0, n_bins - 1)
    ece, bins = 0.0, []
    for k in range(n_bins):
        m = b == k
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - confidence[m].mean())
            bins.append({"bin": k, "lo": edges[k], "hi": edges[k + 1], "n": int(m.sum()),
                         "acc": float(correct[m].mean()), "conf": float(confidence[m].mean())})
    return float(ece), pd.DataFrame(bins)
