"""The accuracies in the README's two method tables must match the committed summaries in results/."""
import json
import re
from pathlib import Path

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
