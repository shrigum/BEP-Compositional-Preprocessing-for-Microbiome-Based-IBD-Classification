import sys
from itertools import combinations
from pathlib import Path

import pandas as pd
import questionary
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "docs" / "results"


def detect_mode(df: pd.DataFrame) -> str:
    if "f1_IBD" in df.columns:
        return "binary"
    return "3-class"


def run_analysis(df: pd.DataFrame, classifier: str) -> pd.DataFrame:
    subset = df[(df["dataset"] == "HMP2") & (df["classifier"] == classifier)]
    variants = subset["preprocessing"].unique().tolist()

    pairs = list(combinations(variants, 2))
    records = []
    sort_cols = ["repeat", "fold"] if "repeat" in subset.columns else ["fold"]
    for a, b in pairs:
        scores_a = subset[subset["preprocessing"] == a].sort_values(sort_cols)["macro_f1"].values
        scores_b = subset[subset["preprocessing"] == b].sort_values(sort_cols)["macro_f1"].values

        if len(scores_a) != len(scores_b) or len(scores_a) < 2:
            continue

        diff = scores_a - scores_b
        if (diff == 0).all():
            p_raw = 1.0
        else:
            _, p_raw = wilcoxon(scores_a, scores_b)

        records.append({
            "preprocessing_A": a,
            "preprocessing_B": b,
            "mean_A": round(scores_a.mean(), 4),
            "mean_B": round(scores_b.mean(), 4),
            "mean_diff": round((scores_a - scores_b).mean(), 4),
            "p_raw": round(p_raw, 6),
        })

    if not records:
        return pd.DataFrame()

    result_df = pd.DataFrame(records)
    _, p_corrected, _, _ = multipletests(result_df["p_raw"].values, method="fdr_bh")
    result_df["p_corrected"] = p_corrected.round(6)
    result_df["significant"] = result_df["p_corrected"] < 0.05
    return result_df.sort_values("p_corrected")


def main():
    per_fold_files = sorted(RESULTS.glob("*/results_per_fold_*.csv")) + sorted(RESULTS.glob("results_per_fold_*.csv"))
    checkpoint_files = sorted(f for f in list(RESULTS.glob("*/checkpoint_*.csv")) + list(RESULTS.glob("checkpoint_*.csv")) if ".manifest." not in f.name)
    all_files = per_fold_files + checkpoint_files
    if not all_files:
        print("No per-fold or checkpoint result files found in docs/results/.")
        return

    selected_file = questionary.select(
        "Select results file:",
        choices=[str(f.relative_to(RESULTS)) for f in all_files],
    ).ask()
    if not selected_file:
        return

    selected_path = RESULTS / selected_file
    df = pd.read_csv(selected_path)
    out_dir = selected_path.parent
    mode = detect_mode(df)
    print(f"  Detected mode: {mode}")

    hmp2 = df[df["dataset"] == "HMP2"]
    if hmp2.empty:
        print("No HMP2 rows found in this file.")
        return

    classifiers = hmp2["classifier"].unique().tolist()
    selected_classifiers = questionary.checkbox(
        "Select classifiers to analyse:",
        choices=[questionary.Choice(c, checked=True) for c in classifiers],
    ).ask()
    if not selected_classifiers:
        return

    all_results = []
    for clf in selected_classifiers:
        result_df = run_analysis(df, clf)
        if result_df.empty:
            print(f"\n  {clf}: not enough data to test.")
            continue
        result_df.insert(0, "classifier", clf)
        all_results.append(result_df)

        sig = result_df[result_df["significant"]]
        print(f"\n{'='*60}")
        print(f"  {clf}  ({mode}, HMP2)")
        print(f"  {len(sig)} / {len(result_df)} pairs significant after BH correction (p < 0.05)")
        if not sig.empty:
            print(sig[["preprocessing_A", "preprocessing_B", "mean_diff", "p_corrected"]].to_string(index=False))

    if not all_results:
        return

    combined = pd.concat(all_results, ignore_index=True)

    if questionary.confirm("Save results?", default=True).ask():
        from datetime import datetime
        ts = datetime.now().strftime("%d%m%Y_%H%M")
        out_path = out_dir / f"statistical_analysis_{ts}.csv"
        combined.to_csv(out_path, index=False)
        print(f"\nSaved to {out_path.relative_to(ROOT)}")


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "scripts"))
    main()
