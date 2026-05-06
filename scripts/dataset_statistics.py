import pandas as pd
import numpy as np
import json
from pathlib import Path

ROOT = Path(__file__).parent.parent
DATA = ROOT / "data"
DOCS = ROOT / "docs"
DOCS.mkdir(exist_ok=True)

PREPARE_HINT = "Run `make prepare` first (and download the raw data per the README)."


def _require_files(*paths: Path, hint: str = PREPARE_HINT) -> None:
    missing = [p for p in paths if not p.exists()]
    if missing:
        msg = "missing required file(s):\n" + "\n".join(f"    - {p.relative_to(ROOT)}" for p in missing)
        if hint:
            msg += f"\n  {hint}"
        raise FileNotFoundError(msg)


def load_hmp2():
    tax_path = DATA / "hmp2" / "hmp2_species.csv"
    labels_path = DATA / "hmp2" / "hmp2_labels.csv"
    meta_path = DATA / "hmp2" / "hmp2_metadata_2018-08-20.csv"
    _require_files(tax_path, labels_path, meta_path)

    tax = pd.read_csv(tax_path, index_col=0).T
    labels = pd.read_csv(labels_path, index_col=0)["diagnosis"]
    # map sample ids to participant ids for subject-level CV grouping
    # sample index format: "CSM5FZ3N_P_profile", external id in metadata: "CSM5FZ3N_P"
    meta = pd.read_csv(meta_path, low_memory=False)
    mgx = meta[meta["data_type"] == "metagenomics"][["External ID", "Participant ID"]].dropna()
    ext_to_subject = mgx.set_index("External ID")["Participant ID"].to_dict()
    external_ids = tax.index.str.replace("_profile$", "", regex=True)
    groups = external_ids.map(ext_to_subject)
    # fall back to sample id for any unmatched rows
    groups = groups.where(groups.notna(), other=pd.Series(tax.index.tolist(), index=tax.index))
    groups.index = tax.index
    return tax, labels, groups


def load_franzosa():
    tax_path = DATA / "franzosa_ibd_2019" / "franzosa_species.csv"
    labels_path = DATA / "franzosa_ibd_2019" / "franzosa_labels.csv"
    _require_files(tax_path, labels_path)

    tax = pd.read_csv(tax_path, index_col=0).T
    labels = pd.read_csv(labels_path, index_col=0)["diagnosis"]
    # one sample per subject, groups equal sample ids
    groups = pd.Series(tax.index, index=tax.index)
    return tax, labels, groups


def load_sun():
    tax_path = DATA / "gmcommondiseases" / "sun_species.csv"
    labels_path = DATA / "gmcommondiseases" / "sun_labels.csv"
    _require_files(tax_path, labels_path)

    tax = pd.read_csv(tax_path, index_col=0).T
    labels = pd.read_csv(labels_path, index_col=0)["diagnosis"]
    # one sample per subject, groups equal sample ids
    groups = pd.Series(tax.index, index=tax.index)
    return tax, labels, groups


def compute_stats(tax: pd.DataFrame, labels: pd.Series, name: str) -> dict:
    n_samples = len(labels)
    n_features = tax.shape[1]
    sparsity = (tax == 0).values.sum() / (n_samples * n_features)
    depth_per_sample = tax.sum(axis=1)

    class_dist = labels.value_counts().to_dict()
    # keep CD/UC/nonIBD in the same order across all datasets
    ordered = {k: class_dist.get(k, 0) for k in ["CD", "UC", "nonIBD"]}

    return {
        "dataset": name,
        "n_samples": int(n_samples),
        "n_features": int(n_features),
        "sparsity_pct": round(float(sparsity * 100), 2),
        "mean_depth": round(float(depth_per_sample.mean()), 2),
        "std_depth": round(float(depth_per_sample.std()), 2),
        "n_CD": ordered["CD"],
        "n_UC": ordered["UC"],
        "n_nonIBD": ordered["nonIBD"],
    }


def main():
    datasets = [
        ("HMP2",                        load_hmp2),
        ("Franzosa_IBD_2019",           load_franzosa),
        ("Sun_et_al_GM_common_diseases", load_sun),
    ]

    results = []
    for name, loader in datasets:
        print(f"Loading {name}...")
        try:
            tax, labels, _ = loader()
        except FileNotFoundError as e:
            print(f"  Skipping {name}: {e}")
            continue
        results.append(compute_stats(tax, labels, name))

    if not results:
        print("\nNo datasets available. Nothing to compute.")
        return

    print("\n" + "=" * 60)
    for r in results:
        print(f"\nDataset: {r['dataset']}")
        print(f"  Samples:   {r['n_samples']}")
        print(f"  Features:  {r['n_features']}")
        print(f"  Sparsity:  {r['sparsity_pct']}%")
        print(f"  Mean depth:{r['mean_depth']} (std {r['std_depth']})")
        print(f"  CD / UC / nonIBD: {r['n_CD']} / {r['n_UC']} / {r['n_nonIBD']}")

    out_json = DOCS / "dataset_statistics.json"
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)

    summary = pd.DataFrame(results)
    out_csv = DOCS / "dataset_statistics.csv"
    summary.to_csv(out_csv, index=False)

    print(f"\nSaved to {out_json} and {out_csv}")


if __name__ == "__main__":
    main()
