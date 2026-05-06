import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).parent.parent
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT / "scripts"))


def _skip_if_missing(*paths: Path):
    return pytest.mark.skipif(
        not all(p.exists() for p in paths),
        reason=f"data missing ({', '.join(p.name for p in paths if not p.exists())}); run `make prepare`",
    )


hmp2_required = _skip_if_missing(
    DATA / "hmp2" / "hmp2_labels.csv",
    DATA / "hmp2" / "hmp2_species.csv",
)
franzosa_required = _skip_if_missing(
    DATA / "franzosa_ibd_2019" / "franzosa_labels.csv",
    DATA / "franzosa_ibd_2019" / "franzosa_species.csv",
)
sun_required = _skip_if_missing(
    DATA / "gmcommondiseases" / "sun_labels.csv",
    DATA / "gmcommondiseases" / "sun_species.csv",
)


# hmp2 - 1638 metagenomics samples, 578 species features, 3-class IBD diagnosis
@hmp2_required
def test_hmp2_sample_count():
    labels = pd.read_csv(DATA / "hmp2" / "hmp2_labels.csv", index_col=0)
    assert len(labels) == 1626


# species-level + prevalence filter should leave exactly 124 features
@hmp2_required
def test_hmp2_feature_count():
    tax = pd.read_csv(DATA / "hmp2" / "hmp2_species.csv", index_col=0)
    assert tax.shape[0] == 124


# class counts from ibdmdb cohort
@hmp2_required
def test_hmp2_class_distribution():
    labels = pd.read_csv(DATA / "hmp2" / "hmp2_labels.csv", index_col=0)["diagnosis"]
    counts = labels.value_counts()
    assert counts["CD"] == 747
    assert counts["UC"] == 452
    assert counts["nonIBD"] == 427


# cd + uc + nonibd must equal total sample count
@hmp2_required
def test_hmp2_class_counts_sum_to_total():
    labels = pd.read_csv(DATA / "hmp2" / "hmp2_labels.csv", index_col=0)["diagnosis"]
    counts = labels.value_counts()
    assert counts.sum() == len(labels)


# no unexpected label values after diagnosis filter
@hmp2_required
def test_hmp2_labels_only_valid_classes():
    labels = pd.read_csv(DATA / "hmp2" / "hmp2_labels.csv", index_col=0)["diagnosis"]
    assert set(labels.unique()).issubset({"CD", "UC", "nonIBD"})


# taxonomy columns and label index must refer to the same sample ids
@hmp2_required
def test_hmp2_tax_columns_match_label_index():
    tax = pd.read_csv(DATA / "hmp2" / "hmp2_species.csv", index_col=0)
    labels = pd.read_csv(DATA / "hmp2" / "hmp2_labels.csv", index_col=0)
    assert set(tax.columns) == set(labels.index)


# relative abundance profiles must be non-negative
@hmp2_required
def test_hmp2_no_negative_values():
    tax = pd.read_csv(DATA / "hmp2" / "hmp2_species.csv", index_col=0)
    assert (tax.values >= 0).all()


# all samples must have at least one detected species after zero-sum filter
@hmp2_required
def test_hmp2_no_zero_sum_samples():
    tax = pd.read_csv(DATA / "hmp2" / "hmp2_species.csv", index_col=0)
    assert (tax.sum(axis=0) > 0).all()


# franzosa - 220 samples, high feature count due to shotgun sequencing
@franzosa_required
def test_franzosa_sample_count():
    labels = pd.read_csv(DATA / "franzosa_ibd_2019" / "franzosa_labels.csv", index_col=0)
    assert len(labels) == 220


# species-level + prevalence filter should leave exactly 17433 features
@franzosa_required
def test_franzosa_feature_count():
    tax = pd.read_csv(DATA / "franzosa_ibd_2019" / "franzosa_species.csv", index_col=0)
    assert tax.shape[0] == 17433


# class counts from franzosa 2019 cohort
@franzosa_required
def test_franzosa_class_distribution():
    labels = pd.read_csv(DATA / "franzosa_ibd_2019" / "franzosa_labels.csv", index_col=0)["diagnosis"]
    counts = labels.value_counts()
    assert counts["CD"] == 88
    assert counts["UC"] == 76
    assert counts["nonIBD"] == 56


# cd + uc + nonibd must equal total sample count
@franzosa_required
def test_franzosa_class_counts_sum_to_total():
    labels = pd.read_csv(DATA / "franzosa_ibd_2019" / "franzosa_labels.csv", index_col=0)["diagnosis"]
    counts = labels.value_counts()
    assert counts.sum() == len(labels)


# control label must be unified to nonibd during preparation
@franzosa_required
def test_franzosa_labels_only_valid_classes():
    labels = pd.read_csv(DATA / "franzosa_ibd_2019" / "franzosa_labels.csv", index_col=0)["diagnosis"]
    assert set(labels.unique()).issubset({"CD", "UC", "nonIBD"})


# taxonomy columns and label index must refer to the same sample ids
@franzosa_required
def test_franzosa_tax_columns_match_label_index():
    tax = pd.read_csv(DATA / "franzosa_ibd_2019" / "franzosa_species.csv", index_col=0)
    labels = pd.read_csv(DATA / "franzosa_ibd_2019" / "franzosa_labels.csv", index_col=0)
    assert set(tax.columns) == set(labels.index)


# franzosa raw values are 0-1 fractions; prepare_datasets scales them to 0-100
@franzosa_required
def test_franzosa_scaled_to_100():
    tax = pd.read_csv(DATA / "franzosa_ibd_2019" / "franzosa_species.csv", index_col=0)
    assert tax.values.max() <= 100.0


# all samples must have at least one detected species after zero-sum filter
@franzosa_required
def test_franzosa_no_zero_sum_samples():
    tax = pd.read_csv(DATA / "franzosa_ibd_2019" / "franzosa_species.csv", index_col=0)
    assert (tax.sum(axis=0) > 0).all()


# sun et al. - severely imbalanced, nonibd comprises over 94% of 2125 samples
@sun_required
def test_sun_sample_count():
    labels = pd.read_csv(DATA / "gmcommondiseases" / "sun_labels.csv", index_col=0)
    assert len(labels) == 2125


# species-level + prevalence filter should leave exactly 302 features
@sun_required
def test_sun_feature_count():
    tax = pd.read_csv(DATA / "gmcommondiseases" / "sun_species.csv", index_col=0)
    assert tax.shape[0] == 302


# class counts from sun et al. gm common diseases cohort
@sun_required
def test_sun_class_distribution():
    labels = pd.read_csv(DATA / "gmcommondiseases" / "sun_labels.csv", index_col=0)["diagnosis"]
    counts = labels.value_counts()
    assert counts["CD"] == 87
    assert counts["UC"] == 25
    assert counts["nonIBD"] == 2013


# cd + uc + nonibd must equal total sample count
@sun_required
def test_sun_class_counts_sum_to_total():
    labels = pd.read_csv(DATA / "gmcommondiseases" / "sun_labels.csv", index_col=0)["diagnosis"]
    counts = labels.value_counts()
    assert counts.sum() == len(labels)


# control/health/healthy labels must all be unified to nonibd during preparation
@sun_required
def test_sun_labels_only_valid_classes():
    labels = pd.read_csv(DATA / "gmcommondiseases" / "sun_labels.csv", index_col=0)["diagnosis"]
    assert set(labels.unique()).issubset({"CD", "UC", "nonIBD"})


# taxonomy columns and label index must refer to the same sample ids
@sun_required
def test_sun_tax_columns_match_label_index():
    tax = pd.read_csv(DATA / "gmcommondiseases" / "sun_species.csv", index_col=0)
    labels = pd.read_csv(DATA / "gmcommondiseases" / "sun_labels.csv", index_col=0)
    assert set(tax.columns) == set(labels.index)


# all samples must have at least one detected species after zero-sum filter
@sun_required
def test_sun_no_zero_sum_samples():
    tax = pd.read_csv(DATA / "gmcommondiseases" / "sun_species.csv", index_col=0)
    assert (tax.sum(axis=0) > 0).all()


# relative abundance profiles must be non-negative
@sun_required
def test_sun_no_negative_values():
    tax = pd.read_csv(DATA / "gmcommondiseases" / "sun_species.csv", index_col=0)
    assert (tax.values >= 0).all()
