"""Predict the Kaggle test set with one of the two final models (no training, no AdaBN).

Parts of this code were generated with an LLM (Claude, ChatGPT or Codex) and reviewed by the team.

    python scripts/predict_final.py --track 10M --out predictions_10M.csv
    python scripts/predict_final.py --track 1M --test-dir data/kaggle/testset/testset --out predictions_1M.csv

Tracks (files in ``submission/track_<track>/``):

- ``10M``: E09a, EfficientNet-B0, 4,022,950 parameters (notebooks/FINAL_10M.ipynb)
- ``1M``: E26b, MobileNetV3-Small, 934,074 parameters (notebooks/FINAL_1M.ipynb)

Each folder holds ``checkpoint.pt`` (the trained weights, a state dict), ``config.json`` (network name, bands and
input normalisation of the run, needed to rebuild the network) and ``predictions.csv`` (the submitted file). The model
is rebuilt with ``src.models.build_model`` and predicts with ``src.training.predict_proba(tta=True)``: the class
probabilities averaged over the 8 rotations/flips of each image, exactly as for the submitted files. The test images
are used as they are (12 bands, no correction); only the EuroSAT training images were corrected (``hist_split``).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data import TEST_BANDS, TEST_DIR, band_index, read_test_npy  # noqa: E402
from src.models import MEDIUM_TRACK_LIMIT, SMALL_TRACK_LIMIT, build_model  # noqa: E402
from src.training import Normalizer, predict_proba, to_device_images, write_submission  # noqa: E402
from src.utils import count_parameters, describe_device, get_device  # noqa: E402

SUBMISSION_DIR = PROJECT_ROOT / "submission"
TRACK_LIMITS = {"10M": MEDIUM_TRACK_LIMIT, "1M": SMALL_TRACK_LIMIT}


def load_test_dir(test_dir: Path) -> tuple[np.ndarray, pd.DataFrame]:
    """Read every ``test_<id>.npy`` file in ``test_dir``.

    Each file is one image (64, 64, 12) in ``TEST_BANDS`` order. Returns the images as (N, 12, 64, 64) uint16, in
    ascending test id (the order of the competition's ``test.csv``), and a DataFrame with the column ``test_id``.
    """
    files = {}
    for path in Path(test_dir).glob("test_*.npy"):
        match = re.fullmatch(r"test_(\d+)\.npy", path.name)
        if match:
            files[int(match.group(1))] = path
    if not files:
        raise FileNotFoundError(f"no test_<id>.npy files in {test_dir}")
    ids = sorted(files)
    images = np.empty((len(ids), len(TEST_BANDS), 64, 64), dtype=np.uint16)
    for i, test_id in enumerate(ids):
        images[i] = read_test_npy(files[test_id])
    return images, pd.DataFrame({"test_id": ids})


def load_final_model(track: str, device: torch.device) -> tuple[torch.nn.Module, Normalizer, dict]:
    """Rebuild the final model of ``track`` ("10M" or "1M") from ``submission/track_<track>/``.

    The network is built by ``src.models.build_model`` from ``config.json`` (without downloading pretrained
    weights), the weights come from ``checkpoint.pt``, and the parameter count is checked against the track limit.
    Returns (model in eval mode on ``device``, input normaliser, config).
    """
    folder = SUBMISSION_DIR / f"track_{track}"
    config = json.loads((folder / "config.json").read_text())
    model = build_model(config["model"], bands=config["bands"], pretrained=False,
                        input_layer=config.get("input_layer"), **config.get("model_kwargs", {}))
    model.load_state_dict(torch.load(folder / "checkpoint.pt", map_location="cpu", weights_only=True))
    n_params = count_parameters(model)
    assert n_params <= TRACK_LIMITS[track], f"{n_params:,} parameters, {track} limit {TRACK_LIMITS[track]:,}"
    return model.to(device).eval(), Normalizer(**config["normalizer"]), config


def predict(track: str, test_dir: Path, out: Path, device: torch.device | None = None) -> pd.DataFrame:
    """Predict every image in ``test_dir`` with the final model of ``track`` and write a Kaggle CSV to ``out``.

    8-view test-time augmentation (``predict_proba(tta=True)``), no AdaBN. The CSV has the columns ``test_id`` and
    ``label`` (class name), one row per image in ascending test id. Returns the written table.
    """
    device = device or get_device()
    model, normalizer, config = load_final_model(track, device)
    images, test_ids = load_test_dir(test_dir)
    images = images[:, [band_index(b) for b in config["bands"]]]
    with torch.no_grad():
        prob = predict_proba(model, to_device_images(images, device), normalizer, tta=True)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    return write_submission(prob, test_ids, out)


def main() -> None:
    """Command line: --track 10M|1M, --test-dir, --out."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--track", required=True, choices=sorted(TRACK_LIMITS), help="10M (E09a) or 1M (E26b)")
    parser.add_argument("--test-dir", type=Path, default=TEST_DIR,
                        help=f"folder with test_<id>.npy files (default: {TEST_DIR.relative_to(PROJECT_ROOT)})")
    parser.add_argument("--out", type=Path, required=True, help="CSV to write (test_id,label)")
    args = parser.parse_args()
    device = get_device()
    print(f"Track {args.track}, device {describe_device(device)}")
    table = predict(args.track, args.test_dir, args.out, device)
    print(f"Wrote {len(table):,} predictions to {args.out}")
    print(table["label"].value_counts().to_string())


if __name__ == "__main__":
    main()
