import sys
from itertools import combinations
from pathlib import Path

import pandas as pd
import questionary
from scipy.stats import mannwhitneyu, wilcoxon
from statsmodels.stats.multitest import multipletests

PREPROCESSING_FAMILIES = {
    "compositional":        ["clr", "ilr", "alr", "rclr"],
    "distribution-shaping": ["rank", "quantile", "zscore"],
    "normalization":        ["raw", "tss", "tss_log", "arcsine_sqrt"],
    "chained":              ["rclr_quantile", "rclr_zscore", "tss_log_zscore"],
    "binary":               ["presence"],
}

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


def run_family_rank_analysis(df: pd.DataFrame, classifiers: list[str]) -> pd.DataFrame:
    """
    For each classifier, rank preprocessing variants by mean macro F1, then
    run Mann-Whitney U tests comparing the rank positions of preprocessing
    families against each other (distribution-shaping vs compositional, etc.).
    """
    variant_to_family = {v: fam for fam, variants in PREPROCESSING_FAMILIES.items() for v in variants}
    records = []

    for clf in classifiers:
        subset = df[(df["dataset"] == "HMP2") & (df["classifier"] == clf)]
        if subset.empty:
            continue

        mean_f1 = subset.groupby("preprocessing")["macro_f1"].mean().sort_values(ascending=False)
        ranks = {variant: rank + 1 for rank, variant in enumerate(mean_f1.index)}

        family_ranks: dict[str, list[int]] = {}
        for variant, rank in ranks.items():
            fam = variant_to_family.get(variant)
            if fam:
                family_ranks.setdefault(fam, []).append(rank)

        family_pairs = list(combinations(sorted(family_ranks.keys()), 2))
        for fam_a, fam_b in family_pairs:
            ranks_a = family_ranks[fam_a]
            ranks_b = family_ranks[fam_b]
            if len(ranks_a) < 2 or len(ranks_b) < 2:
                continue
            stat, p = mannwhitneyu(ranks_a, ranks_b, alternative="two-sided")
            median_a = sorted(ranks_a)[len(ranks_a) // 2]
            median_b = sorted(ranks_b)[len(ranks_b) // 2]
            records.append({
                "classifier": clf,
                "family_A": fam_a,
                "family_B": fam_b,
                "n_A": len(ranks_a),
                "n_B": len(ranks_b),
                "median_rank_A": median_a,
                "median_rank_B": median_b,
                "U_statistic": round(stat, 4),
                "p_value": round(p, 6),
            })

    if not records:
        return pd.DataFrame()

    result_df = pd.DataFrame(records)
    _, p_corrected, _, _ = multipletests(result_df["p_value"].values, method="fdr_bh")
    result_df["p_corrected"] = p_corrected.round(6)
    result_df["significant"] = result_df["p_corrected"] < 0.05
    return result_df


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

    print(f"\n{'='*60}")
    print("  Family-rank analysis (Mann-Whitney U, BH-corrected)")
    print(f"{'='*60}")
    family_results = run_family_rank_analysis(df, selected_classifiers)
    if not family_results.empty:
        print(family_results[["classifier", "family_A", "family_B", "median_rank_A", "median_rank_B", "p_corrected", "significant"]].to_string(index=False))
    else:
        print("  Not enough data for family-rank analysis.")

    if questionary.confirm("Save results?", default=True).ask():
        from datetime import datetime
        ts = datetime.now().strftime("%d%m%Y_%H%M")
        out_path = out_dir / f"statistical_analysis_{ts}.csv"
        combined.to_csv(out_path, index=False)
        if not family_results.empty:
            family_out_path = out_dir / f"family_rank_analysis_{ts}.csv"
            family_results.to_csv(family_out_path, index=False)
            print(f"Saved family-rank results to {family_out_path.relative_to(ROOT)}")
        print(f"\nSaved to {out_path.relative_to(ROOT)}")


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "scripts"))
    main()
