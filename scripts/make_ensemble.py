"""Build an ensemble submission from saved runs, without a notebook (same method as E15).

Parts of this code were generated with an LLM (Claude, ChatGPT or Codex) and reviewed by the team.

Each member predicts the 8 rotated/flipped views of every Kaggle image with its own bands and input
layer; the probabilities are averaged over views and members. The result is saved like an E15
ensemble: runs/<date>_ensemble_<name>_<members>/ with config.json, metrics.json, submission.csv.

Usage (from the repository root):
    python scripts/make_ensemble.py --name e15j --members E09a E12a+AdaBN E13a+AdaBN E17a E20a
Members are short names from KNOWN below, or run folder names without the date prefix.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import PROJECT_ROOT, TEST_BANDS  # noqa: E402
from src.experiment import class_mix, find_run, load_experiment_data, view_agreement  # noqa: E402
from src.training import load_run, new_run_dir, predict_views, write_submission  # noqa: E402
from src.utils import describe_device, get_device  # noqa: E402

KNOWN = {
    "E09a": "pl_r3_view_agree_contrast_aug_hist_split_effb0",
    "E12a+AdaBN": "adabn_balanced_pl_r4_view_agree_contrast_aug_hist_split_effb0",
    "E13a+AdaBN": "adabn_balanced_indices_pl_r3_view_agree_contrast_aug_hist_split_effb0",
    "E17a": "l2a_pl_r3_view_agree_contrast_aug_effb0",
    "E17b": "l2a_summer_pl_r3_view_agree_contrast_aug_effb0",
    "E18a": "all_sets_pl_r3_view_agree_contrast_aug_effb0",
    "E20a": "pl_r3_view_agree_contrast_aug_hist_split_effb2_x2",
}


def main() -> None:
    """Command line: average the members' 8-view probabilities on the Kaggle images and write a new ensemble run
    folder."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True, help="ensemble name, e.g. e15j")
    parser.add_argument("--members", nargs="+", required=True, help="short names or run names")
    args = parser.parse_args()

    device = get_device()
    print("Device:", describe_device(device))
    data = load_experiment_data(list(TEST_BANDS), ["hist_split"], device)
    ref_pred = None
    views, te_prob, dirs = {}, {}, {}
    for member in args.members:
        run = KNOWN.get(member, member)
        dirs[member] = find_run(run)
        model, normalizer, config = load_run(dirs[member], device)
        idx = torch.tensor([TEST_BANDS.index(b) for b in config["bands"]], device=device)
        views[member] = predict_views(model, data.kg_images[:, idx], normalizer)
        te_prob[member] = predict_views(model, data.te_images[:, idx], normalizer).mean(0)
        print(f"  {member:12s} {dirs[member].name}")
        if ref_pred is None:
            ref_pred = views[member].mean(0).argmax(1)
        del model
        if device.type == "mps":
            torch.mps.empty_cache()

    v = np.mean(list(views.values()), axis=0)
    p = v.mean(0)
    te = np.mean(list(te_prob.values()), axis=0)
    short = "_".join(m.split("+")[0].lower() for m in args.members)
    out = new_run_dir(f"ensemble_{args.name.lower()}_{short}")
    (out / "config.json").write_text(json.dumps({
        "run_name": out.name, "notebook": "scripts/make_ensemble.py", "variant": args.name,
        "method": "ensemble (mean of TTA probabilities)", "description": "average of " + ", ".join(args.members),
        "members": [str(d.relative_to(PROJECT_ROOT)) for d in dirs.values()]}, indent=2))
    (out / "metrics.json").write_text(json.dumps({
        "internal_test_acc": float((te.argmax(1) == data.y_te).mean()),
        "kaggle_mean_confidence": float(p.max(1).mean()), "kaggle_view_agreement": view_agreement(v),
        "kaggle_predicted_mix_pct": class_mix(p).round(2).to_dict(), "kaggle_public_score": None}, indent=2))
    write_submission(p, data.test_ids, out / "submission.csv")
    same = (p.argmax(1) == ref_pred).mean()
    print(f"\n{args.name}: {out.relative_to(PROJECT_ROOT)}/submission.csv")
    print(f"  confidence {p.max(1).mean():.1%}, view agreement {view_agreement(v):.1%}, "
          f"same class as {args.members[0]} {same:.1%}")


if __name__ == "__main__":
    main()
