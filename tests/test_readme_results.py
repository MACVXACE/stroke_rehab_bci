"""The accuracies in the README's two method tables, and its majority-class baseline, must match results/."""
import json
import re
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")
RPA = json.loads((ROOT / "results" / "rpa_comparison_summary.json").read_text())
DCD = json.loads((ROOT / "results" / "dcd_rls_summary.json").read_text())


def percentages(function):
    row = next(line for line in README.splitlines() if line.startswith(f"| `{function}`"))
    return re.findall(r"\d+\.\d(?=%)", row)


@pytest.mark.parametrize("function, summary, keys", [
    ("evaluate_loso_rpa_unsupervised", RPA,
     ["rpa_unsupervised_acc_mean", "rpa_unsupervised_acc_std", "baseline_riemann_acc_mean"]),
    ("evaluate_loso_tangent_space", RPA, ["tangent_space_acc_mean", "tangent_space_acc_std"]),
    ("evaluate_loso_dcd_rls", DCD, ["dcd_rls_acc_mean"]),
    ("evaluate_loso_dcd_rls_csp", DCD, ["dcd_rls_csp_acc_mean", "baseline_csp_lda_acc_mean"]),
])
def test_readme_table_matches_results(function, summary, keys):
    assert summary["n_subjects"] == 50
    assert percentages(function) == [f"{100 * summary[key]:.1f}" for key in keys]


def test_readme_majority_class_baseline_matches_predictions():
    files = list((ROOT / "results" / "predictions").glob("subject_*.npz"))
    assert len(files) == RPA["n_subjects"]
    splits = {tuple(np.bincount(np.load(f)["y_test"], minlength=2).tolist()) for f in files}
    assert len(splits) == 1, f"class split differs between subjects: {splits}"
    left, right = splits.pop()
    accuracy = 100 * max(left, right) / (left + right)
    assert (f"scores **{accuracy:.1f}%** for each of the {len(files)} held-out subjects "
            f"({left} left vs. {right} right trials") in " ".join(README.split())
