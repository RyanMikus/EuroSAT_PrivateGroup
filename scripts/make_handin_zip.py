"""Build the hand-in zip from the files tracked in Git, without most of the model weights.

Parts of this code were generated with an LLM (Claude, ChatGPT or Codex) and reviewed by the team.

The repository keeps the weights (``model.pt``, ``bn_state.pt``) of every run submitted to Kaggle, about 545 MB.
The zip keeps only the weights that ``notebooks/FINAL_10M.ipynb``, ``notebooks/FINAL_1M.ipynb`` and
``scripts/predict_final.py`` load (``KEPT_WEIGHTS`` below); every other weight file stays on GitHub and is linked in
``checkpoints.md``. All other tracked files (configs, histories, metrics, submissions, notebooks, code, artifacts) are
included unchanged.

Usage (from the repository root)::

    python scripts/make_handin_zip.py                        # writes ../EuroSAT_PrivateGroup_handin.zip
    python scripts/make_handin_zip.py --out /some/folder/handin.zip
    python scripts/make_handin_zip.py --write-checkpoints-md # (re)write checkpoints.md, then stop

Tracked files deleted in the working tree are left out. Files not yet committed are left out too (and listed),
unless ``--include-untracked`` is given; ignored files (``data/``, caches) are never included.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GITHUB_BLOB = "https://github.com/RyanMikus/EuroSAT_PrivateGroup/blob/master"
WEIGHT_NAMES = ("model.pt", "bn_state.pt")

# The weights the hand-in code loads, with where it loads them. predict_final.py loads only submission/.
KEPT_WEIGHTS = {
    "runs/2026-10-15_1829_pl_r3_view_agree_contrast_aug_hist_split_effb0/model.pt":
        "E09a (10M final): FINAL_10M load_saved_model(LOAD_RUNS['E09a']); FINAL_1M teacher load_run(TEACHER_RUN)",
    "runs/2026-10-12_1626_adabn_balanced_pseudo_label_r2_x2_contrast_aug_hist_split_effb0/model.pt":
        "E06c + AdaBN: FINAL_10M teacher_predictions(TEACHER) -> find_run, rebuilds the round-3 pseudo-labels",
    "runs/2026-12-11_1348_distill_e09a_t4_contrast_aug_hist_split_mnv3s/model.pt":
        "E26b (1M final): FINAL_1M load_saved_model(LOAD_RUNS['E26b'])",
    "runs/2026-10-24_2328_pl_r3_view_agree_contrast_aug_hist_split_mnv3s/model.pt":
        "E10a: FINAL_1M comparison, load_run(E10A_RUN)",
}


def git_files(*args: str) -> list[str]:
    """Paths printed by a read-only ``git ls-files`` call, relative to the repository root."""
    out = subprocess.run(["git", "ls-files", "-z", *args], cwd=PROJECT_ROOT, check=True,
                         capture_output=True).stdout.decode()
    return sorted(p for p in out.split("\0") if p)


def is_weight_file(path: str) -> bool:
    """True for a run's weight file (``runs/<run>/model.pt`` or ``runs/<run>/bn_state.pt``)."""
    parts = path.split("/")
    return len(parts) == 3 and parts[0] == "runs" and parts[2] in WEIGHT_NAMES


def excluded_weights() -> list[str]:
    """Tracked weight files that the zip leaves out (all except ``KEPT_WEIGHTS``)."""
    tracked = git_files()
    missing = [p for p in KEPT_WEIGHTS if p not in tracked]
    assert not missing, f"kept weights not tracked in Git: {missing}"
    return [p for p in tracked if is_weight_file(p) and p not in KEPT_WEIGHTS]


def checkpoints_table() -> str:
    """Contents of ``checkpoints.md``: one row per left-out weight file, with its GitHub link."""
    lines = ["# Checkpoints not in the hand-in zip", "",
             "The hand-in zip (`scripts/make_handin_zip.py`) keeps only the weights that `notebooks/FINAL_10M.ipynb`, "
             "`notebooks/FINAL_1M.ipynb` and `scripts/predict_final.py` load. The weights below are left out; each "
             "is in the repository on GitHub (master). To use one, download it into the same `runs/` folder of the "
             "unpacked zip: its `config.json`, `history.csv`, `metrics.json` and `submission.csv` are already there.",
             "", "| Experiment | Run folder | File | Size (MB) | Kaggle public | GitHub |", "|---|---|---|---|---|---|"]
    for path in excluded_weights():
        run_dir = PROJECT_ROOT / Path(path).parent
        config = json.loads((run_dir / "config.json").read_text())
        metrics = json.loads((run_dir / "metrics.json").read_text()) if (run_dir / "metrics.json").exists() else {}
        score = metrics.get("kaggle_public_score")
        name = config.get("variant") or config.get("notebook", "").split("_")[0]
        if "adabn" in run_dir.name.split("_", 2)[-1].split("_")[:1]:
            name += " + AdaBN"
        lines.append(f"| {name} | `{run_dir.name}` | `{Path(path).name}` | "
                     f"{(PROJECT_ROOT / path).stat().st_size / 1e6:.1f} | "
                     f"{'–' if score is None else f'{100 * score:.2f}%'} | [link]({GITHUB_BLOB}/{path}) |")
    return "\n".join(lines) + "\n"


def zip_members(include_untracked: bool) -> tuple[list[str], list[str]]:
    """(files to zip, untracked files left out). Tracked files that exist, minus the left-out weights."""
    leave_out = set(excluded_weights())
    files = [p for p in git_files() if (PROJECT_ROOT / p).is_file() and p not in leave_out]
    untracked = [p for p in git_files("--others", "--exclude-standard") if (PROJECT_ROOT / p).is_file()]
    if include_untracked:
        return sorted(files + untracked), []
    return files, untracked


def build_zip(out: Path, include_untracked: bool = False) -> Path:
    """Write the hand-in zip to ``out`` (outside the repository); files sit under ``<repo folder name>/``."""
    out = out.resolve()
    assert PROJECT_ROOT not in out.parents, f"the zip must be written outside the repository, not {out}"
    listed = checkpoints_table()
    current = (PROJECT_ROOT / "checkpoints.md").read_text() if (PROJECT_ROOT / "checkpoints.md").exists() else ""
    assert current == listed, "checkpoints.md does not match the left-out weights: run with --write-checkpoints-md"

    files, untracked = zip_members(include_untracked)
    print("Weights kept in the zip (loaded by the FINAL notebooks):")
    for path, where in KEPT_WEIGHTS.items():
        print(f"  {path}\n      {where}")
    print(f"Weights left out: {len(excluded_weights())} files (listed with GitHub links in checkpoints.md)")
    if untracked:
        print(f"Not committed, left out ({len(untracked)}; use --include-untracked to add them): {', '.join(untracked)}")

    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for path in files:
            zf.write(PROJECT_ROOT / path, f"{PROJECT_ROOT.name}/{path}")
    print(f"Wrote {out}: {len(files)} files, {out.stat().st_size / 1e6:.1f} MB")
    return out


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT.parent / f"{PROJECT_ROOT.name}_handin.zip",
                        help="zip file to write (default: next to the repository folder)")
    parser.add_argument("--include-untracked", action="store_true",
                        help="also add files not yet committed (but never ignored ones)")
    parser.add_argument("--write-checkpoints-md", action="store_true",
                        help="write checkpoints.md from the left-out weights and stop")
    args = parser.parse_args()
    if args.write_checkpoints_md:
        (PROJECT_ROOT / "checkpoints.md").write_text(checkpoints_table())
        print(f"Wrote checkpoints.md ({len(excluded_weights())} left-out weight files)")
        return
    build_zip(args.out, args.include_untracked)


if __name__ == "__main__":
    main()
