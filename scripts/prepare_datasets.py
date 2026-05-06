import pandas as pd
from pathlib import Path

ROOT = Path(__file__).parent.parent
DATA = ROOT / "data"


def _require_files(*paths: Path, hint: str = "") -> None:
    missing = [p for p in paths if not p.exists()]
    if missing:
        msg = "missing required file(s):\n" + "\n".join(f"    - {p.relative_to(ROOT)}" for p in missing)
        if hint:
            msg += f"\n  {hint}"
        raise FileNotFoundError(msg)


def prepare_hmp2():
    tax_path = DATA / "hmp2" / "hmp2_mgx_taxonomy.tsv"
    meta_path = DATA / "hmp2" / "hmp2_metadata_2018-08-20.csv"
    _require_files(tax_path, meta_path, hint="See README 'Data > 1. HMP2' for download instructions.")

    tax = pd.read_csv(tax_path, sep="\t", index_col=0)
    print(f"  Loaded taxonomy: {tax.shape[0]} features x {tax.shape[1]} samples")

    # drop everything that isn't a species row (genus, family, strain, etc.)
    before = len(tax)
    tax = tax[tax.index.str.contains("s__") & ~tax.index.str.contains("t__")]
    print(f"  Species-level filter: {before} -> {len(tax)} features")

    meta = pd.read_csv(
        meta_path,
        usecols=["External ID", "data_type", "diagnosis"],
        dtype=str
    )
    print(f"  Loaded metadata: {len(meta)} rows")

    # keep only metagenomic samples, not other assay types in the same cohort
    before = len(meta)
    meta = meta[meta["data_type"] == "metagenomics"]
    print(f"  Metagenomics filter: {before} -> {len(meta)} rows")

    # drop samples with no IBD diagnosis label
    before = len(meta)
    meta = meta[meta["diagnosis"].isin(["CD", "UC", "nonIBD"])].copy()
    print(f"  Diagnosis filter (CD/UC/nonIBD): {before} -> {len(meta)} rows")

    # sample ids in the taxonomy file have a _profile suffix
    meta["sample_id"] = meta["External ID"].str.strip() + "_profile"

    # only keep samples that appear in both files
    before_tax_cols = tax.shape[1]
    before_meta_rows = len(meta)
    common = tax.columns.intersection(meta["sample_id"].tolist())
    tax = tax[common]
    meta = meta[meta["sample_id"].isin(common)].set_index("sample_id")[["diagnosis"]]
    print(f"  Intersect taxonomy/metadata: {before_tax_cols} tax cols, {before_meta_rows} meta rows -> {len(common)} common samples")

    # drop features present in fewer than 10% of samples
    before_prev = tax.shape[0]
    prevalent = (tax > 0).mean(axis=1) >= 0.1
    tax = tax[prevalent]
    print(f"  Prevalence filter (>=10%): {before_prev} -> {tax.shape[0]} features")

    # drop samples with no detected species after filtering (likely failed sequencing runs)
    before_zero = tax.shape[1]
    nonzero_samples = tax.columns[tax.sum(axis=0) > 0]
    tax = tax[nonzero_samples]
    meta = meta.loc[nonzero_samples]
    print(f"  Zero-sum filter: {before_zero} -> {tax.shape[1]} samples")

    tax.to_csv(DATA / "hmp2" / "hmp2_species.csv")
    meta.to_csv(DATA / "hmp2" / "hmp2_labels.csv")
    print(f"  Saved: {tax.shape[1]} samples, {tax.shape[0]} species")
    print(f"  Classes: {meta['diagnosis'].value_counts().to_dict()}")


def prepare_franzosa():
    tax_path = DATA / "franzosa_ibd_2019" / "species.tsv"
    meta_path = DATA / "franzosa_ibd_2019" / "metadata.tsv"
    _require_files(tax_path, meta_path, hint="See README 'Data > 3. Franzosa IBD 2019' for download instructions.")

    tax_samples = pd.read_csv(tax_path, sep="\t", index_col=0)
    print(f"  Loaded taxonomy: {tax_samples.shape[0]} samples x {tax_samples.shape[1]} features")

    # columns are full lineage strings. keep only those that reach species level
    before = tax_samples.shape[1]
    species_cols = [c for c in tax_samples.columns if ";s__" in c]
    tax_samples = tax_samples[species_cols]
    print(f"  Species-level filter: {before} -> {len(species_cols)} features")

    # shorten column names to just the species part
    tax_samples.columns = [c.split(";s__")[-1] for c in tax_samples.columns]

    meta = pd.read_csv(
        meta_path,
        sep="\t", usecols=["Sample", "Study.Group"]
    ).set_index("Sample")
    print(f"  Loaded metadata: {len(meta)} rows")

    # drop samples with no IBD diagnosis label
    before = len(meta)
    meta = meta[meta["Study.Group"].isin(["CD", "UC", "Control"])].copy()
    print(f"  Diagnosis filter (CD/UC/Control): {before} -> {len(meta)} rows")

    # rename to match the label used in the other datasets
    meta["Study.Group"] = meta["Study.Group"].replace({"Control": "nonIBD"})

    # only keep samples that appear in both files
    before_tax = tax_samples.shape[0]
    before_meta = len(meta)
    common = tax_samples.index.intersection(meta.index.tolist())
    tax_samples = tax_samples.loc[common]
    meta = meta.loc[common]
    print(f"  Intersect taxonomy/metadata: {before_tax} tax rows, {before_meta} meta rows -> {len(common)} common samples")

    # franzosa stores values as 0-1 fractions; scale to 0-100 to match hmp2 and ye
    tax_samples = tax_samples * 100
    print(f"  Scaled 0-1 -> 0-100 for consistency with other datasets")

    # drop features present in fewer than 10% of samples (tax_samples is samples x features here)
    before_prev = tax_samples.shape[1]
    prevalent = (tax_samples > 0).mean(axis=0) >= 0.1
    tax_samples = tax_samples.loc[:, prevalent]
    print(f"  Prevalence filter (>=10%): {before_prev} -> {tax_samples.shape[1]} features")

    # drop samples with no detected species after filtering (likely failed sequencing runs)
    before_zero = tax_samples.shape[0]
    nonzero_samples = tax_samples.index[tax_samples.sum(axis=1) > 0]
    tax_samples = tax_samples.loc[nonzero_samples]
    meta = meta.loc[nonzero_samples]
    print(f"  Zero-sum filter: {before_zero} -> {tax_samples.shape[0]} samples")

    tax_samples.T.to_csv(DATA / "franzosa_ibd_2019" / "franzosa_species.csv")
    meta.rename(columns={"Study.Group": "diagnosis"}).to_csv(
        DATA / "franzosa_ibd_2019" / "franzosa_labels.csv"
    )
    print(f"  Saved: {tax_samples.shape[0]} samples, {tax_samples.shape[1]} species")
    print(f"  Classes: {meta['Study.Group'].value_counts().to_dict()}")


def prepare_sun():
    tax_path = DATA / "gmcommondiseases" / "mpa4_species.profile"
    meta_path = DATA / "gmcommondiseases" / "sample.group"
    _require_files(tax_path, meta_path, hint="See README 'Data > 2. Sun et al.' for download instructions.")

    tax = pd.read_csv(tax_path, sep="\t", index_col=0)
    print(f"  Loaded taxonomy: {tax.shape[0]} features x {tax.shape[1]} samples")

    # rows starting with s__ are species; anything else is a higher-level grouping
    before = len(tax)
    tax = tax[tax.index.str.startswith("s__")]
    print(f"  Species-level filter: {before} -> {len(tax)} features")

    meta = pd.read_csv(
        meta_path,
        sep="\t", usecols=["Sample", "group"]
    ).set_index("Sample")
    print(f"  Loaded metadata: {len(meta)} rows")

    # the dataset uses several spellings for healthy controls. keep all of them
    before = len(meta)
    keep = {"CD", "UC", "Control", "Health", "Healthy"}
    meta = meta[meta["group"].isin(keep)].copy()
    print(f"  Diagnosis filter (CD/UC/Control/Health/Healthy): {before} -> {len(meta)} rows")

    # unify the three healthy labels into one
    meta["group"] = meta["group"].replace({"Control": "nonIBD", "Health": "nonIBD", "Healthy": "nonIBD"})

    # drop duplicate sample ids before intersection. some samples appear twice in the metadata
    before_dedup = len(meta)
    meta = meta[~meta.index.duplicated(keep="first")]
    print(f"  Dedup metadata: {before_dedup} -> {len(meta)} rows")

    # only keep samples that appear in both files
    before_tax_cols = tax.shape[1]
    before_meta_rows = len(meta)
    common = tax.columns.intersection(meta.index.tolist())
    tax = tax[common]
    meta = meta.loc[common]
    print(f"  Intersect taxonomy/metadata: {before_tax_cols} tax cols, {before_meta_rows} meta rows -> {len(common)} common samples")

    # drop features present in fewer than 10% of samples
    before_prev = tax.shape[0]
    prevalent = (tax > 0).mean(axis=1) >= 0.1
    tax = tax[prevalent]
    print(f"  Prevalence filter (>=10%): {before_prev} -> {tax.shape[0]} features")

    # drop samples with no detected species after filtering (likely failed sequencing runs)
    before_zero = tax.shape[1]
    nonzero_samples = tax.columns[tax.sum(axis=0) > 0]
    tax = tax[nonzero_samples]
    meta = meta.loc[nonzero_samples]
    print(f"  Zero-sum filter: {before_zero} -> {tax.shape[1]} samples")

    tax.to_csv(DATA / "gmcommondiseases" / "sun_species.csv")
    meta.rename(columns={"group": "diagnosis"}).to_csv(
        DATA / "gmcommondiseases" / "sun_labels.csv"
    )
    print(f"  Saved: {tax.shape[1]} samples, {tax.shape[0]} species")
    print(f"  Classes: {meta['group'].value_counts().to_dict()}")


if __name__ == "__main__":
    datasets = [
        ("HMP2", prepare_hmp2),
        ("Franzosa IBD 2019", prepare_franzosa),
        ("Sun et al. (GM common diseases)", prepare_sun),
    ]
    skipped = []
    for name, fn in datasets:
        print(f"\n=== {name} ===")
        try:
            fn()
        except FileNotFoundError as e:
            print(f"  Skipping {name}: {e}")
            skipped.append(name)
    if skipped:
        print(f"\nDone (skipped: {', '.join(skipped)}).")
    else:
        print("\nDone.")
