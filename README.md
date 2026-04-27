# Comparing Compositional Data Preprocessing Methods for Microbiome Machine Learning Tasks

**CSE3000 Research Project** — Stefan Maniu Secuiu, April 2026

**Summary of research plan** *(will change to code description when i get to that)*

## Background

The human microbiome is the community of microorganisms (bacteria, archaea, fungi, viruses) that live in and on the human body. It has a role in many diseases, for example inflammatory bowel disease (IBD) or colorectal cancer.

To study the microbiome, researchers commonly use sequencing techniques like 16S rRNA sequencing and shotgun metagenomics. These techniques produce count tables where each row is a sample and each column is a microbial feature, such as a taxon or a gene.

Microbiome count tables are hard to analyze because the data is sparse (many zero values), high-dimensional (often more features than samples), over-dispersed (higher variability), and compositional. Compositional data is non-negative data that carries relevant information in the ratios between variables rather than in the actual values. Because of this, standard statistical tools can give wrong results when applied directly on raw counts.

To handle these problems, researchers apply preprocessing methods before machine learning. These fall into two families:

- **Normalization methods** (e.g. Total Sum Scaling (TSS), log, rarefaction): correct for uneven sequencing depth but leave the compositional constraint intact.
- **Compositional transformations** (e.g. CLR, ILR, ALR, VST): map the data from the simplex to Euclidean space so that standard statistics apply.

A review by Ibrahimi et al. (2023) of 95 human microbiome ML studies (2011–2022) found: relative abundance used in ~14% of papers, log transformation in ~10%, CLR in ~10%, ILR in only ~3%, ALR not at all, and ~28% of papers did not clearly report their preprocessing. This matters because the preprocessing choice can change final results — an effect expected to be stronger for scale-sensitive classifiers (SVMs, elastic nets) than for tree-based methods like random forests, which are largely invariant to monotonic transformations. Additionally, 16S rRNA and shotgun metagenomic data differ in sparsity and noise structure, so a transformation that works well for one is not guaranteed to transfer.

Despite this, there is no clear consensus on which preprocessing method is best. Most studies test only one or two methods and rarely compare across different classifiers. It is also unknown whether modern tabular deep learning models like TabPFN require the same preprocessing as classical classifiers.

## Research Question

**Which compositional data preprocessing methods are best suited for microbiome machine learning tasks?**

Sub-questions:

1. How do common preprocessing methods (relative abundance, TSS, log, CLR, ILR, arcsine square root, VST) compare when applied with the same classifier on the same dataset?
2. How do combinations of preprocessing steps (e.g. TSS followed by log) perform compared to single transformations?
3. Does the best preprocessing method depend on the type of classifier (e.g. random forest, SVM, elastic net, MLP)?
4. Does a tabular deep learning model like TabPFN need the same preprocessing as classical classifiers, or does it work better with raw or less processed data?

The comparison uses the same train/test splits across all methods and the same classification task. **Primary metric: macro F1 score**, which weights all three diagnosis classes equally regardless of frequency — appropriate given the class imbalance in HMP2 (49% Crohn's disease, 27% ulcerative colitis, 24% non-IBD/healthy). The benchmark focuses on multi-class classification across these three diagnosis groups.

The expected main result is a table or heatmap where rows are preprocessing methods, columns are classifiers, and each cell shows the mean macro F1 score. The trade-off between computational cost and predictive performance will also be examined.

## Method

### Step 1: Data Collection

Three public sources of microbiome data:

- [IBDMDB](https://ibdmdb.org/) (Inflammatory Bowel Disease Multi'omics Database) — metagenomic data from IBD patients and controls
- [MGnify (EBI Metagenomics)](https://www.ebi.ac.uk/metagenomics) — general microbiome datasets
- [GM_common_diseases](https://github.com/yexianingyue/GM_common_diseases) — preprocessed gut microbiome data linked to several diseases

If better or more suitable datasets are found during the literature review, the choice may change.

### Step 2: Preprocessing Pipeline

Implemented in Python, applied **inside the cross-validation loop** to avoid data leakage:

- **Normalization:** relative abundance, TSS, rarefaction, log, square root, z-score, min-max
- **Compositional transformations:** CLR, ILR, ALR, arcsine square root, VST (via DESeq2), RLE, TMM, CSS, GMPR
- **Batch correction:** ComBat-seq or MMUPHin (when batch labels are available)
- **Combinations:** e.g. batch correction + CLR, TSS + log

Cross-validation folds are constructed at the subject level using **stratified group 5-fold CV**, ensuring all samples from the same patient appear in either training or test, never both.

### Step 3: Classifiers

Trained and tuned in scikit-learn using nested cross-validation (5-fold inner loop for tuning, 5-fold outer loop for evaluation):

- Random Forest
- Support Vector Machine (linear and RBF kernels)
- Elastic Net logistic regression
- Multi-Layer Perceptron
- TabPFN or MGM (if time allows)

### Step 4: Evaluation

For each preprocessing–classifier pair, macro F1 is computed on each held-out fold, aggregated to per-subject predictions so that performance reflects generalization to new patients rather than memorization of within-subject patterns.

A task is considered complete when:

- The corresponding code runs on all datasets without errors.
- Results are saved as CSV files and plotted.
- The peer group or the supervisor has reviewed the output.

## Stack

Python 3.11+, scikit-learn, scikit-bio, NumPy, Pandas, PyTorch (if needed for TabPFN or MGM), Matplotlib. Code stored on GitLab for reproducibility.

## Project Timeline

| Week | Dates         | Focus                                                                                                                                                  | Key Deadlines                                                  |
| ---- | ------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------- |
| 1    | 20–26 Apr    | Finalize research plan, set up GitLab repo and Python environment, start literature review                                                             | 26 Apr: research plan text and slides due                      |
| 2    | 27 Apr–3 May | Download and explore all three datasets, compute basic statistics (sparsity, sequencing depth), pipeline sanity check with one method + one classifier | 1 May: ACS Assignment 1 due                                    |
| 3    | 4–10 May     | Implement full preprocessing pipeline: normalization methods and compositional transformations                                                         | 8 May: ACS Assignments 2a and 2b due                           |
| 4    | 11–17 May    | Implement classifiers and nested CV loop, run first baseline experiments                                                                               | 12 May: peer group meeting                                     |
| 5    | 18–24 May    | Midterm poster, prepare full experiment grid                                                                                                           | 18 May: midterm presentation; 20 May: midterm poster due       |
| 6    | 25–31 May    | Run full experiment grid, write Introduction and Materials & Methods                                                                                   | 27 May: peer group meeting                                     |
| 7    | 1–7 Jun      | Paper draft v1, supervisor and peer feedback                                                                                                           | 2 Jun: draft v1 due; 3 Jun: send to supervisor                 |
| 8    | 8–14 Jun     | Paper draft v2, address feedback from Thomas                                                                                                           | 10 Jun: draft v2 due; 12 Jun: send to Thomas                   |
| 9+   | 15–22 Jun    | Final paper, final poster, final presentation                                                                                                          | 21 Jun: final paper due; 22 Jun: final poster and presentation |

If a task takes longer than planned, there is buffer time built in. The optional deep learning model (TabPFN or MGM) can be dropped — the core comparison of classical preprocessing methods and classical classifiers is sufficient to answer the main research question.

## Supervision

- **Bianca-Maria Cosma** — supervisor (regular meetings)
- **Thomas Abeel** — responsible professor

## References

1. Aitchison, J. "The statistical analysis of compositional data (with discussion)." *Journal of the Royal Statistical Society: Series B* 44.2 (1982), pp. 139–177.
2. Gloor, G.B. et al. "It's all relative: analyzing microbiome data as compositions." *Annals of Epidemiology* 26.5 (2016), pp. 322–329. doi: 10.1016/j.annepidem.2016.03.003
3. Hernández Medina, R. et al. "Machine learning and deep learning applications in microbiome research." *ISME Communications* 2 (2022), p. 98. doi: 10.1038/s43705-022-00182-9
4. Hollmann, N. et al. "Accurate predictions on small data with a tabular foundation model." *Nature* 637 (2025), pp. 319–326. doi: 10.1038/s41586-024-08328-6
5. Ibrahimi, E. et al. "Overview of data preprocessing for machine learning applications in human microbiome research." *Frontiers in Microbiology* 14 (2023), p. 1250909. doi: 10.3389/fmicb.2023.1250909
6. Kapoor, S. and Narayanan, A. "Leakage and the reproducibility crisis in ML-based science." *arXiv preprint arXiv:2207.07048* (2022).
7. Marcos-Zambrano, L.J. et al. "Applications of machine learning in human microbiome studies: a review on feature selection, biomarker identification, disease prediction and treatment." *Frontiers in Microbiology* 12 (2021), p. 634511. doi: 10.3389/fmicb.2021.634511
8. McKnight, D.T. et al. "Methods for normalizing microbiome data: An ecological perspective." *Methods in Ecology and Evolution* 10.3 (2019), pp. 389–400. doi: 10.1111/2041-210X.13115
9. Quinn, T.P. et al. "Understanding sequencing data as compositions: an outlook and review." *Bioinformatics* 34.16 (2018), pp. 2870–2878. doi: 10.1093/bioinformatics/bty175
10. Weiss, S. et al. "Normalization and microbial differential abundance strategies depend upon data characteristics." *Microbiome* 5.1 (2017), p. 27. doi: 10.1186/s40168-017-0237-y

> **Note:** Some papers cited here were identified through the review by Ibrahimi et al. [5] and have not yet been read in full. Each cited claim will be verified against the original papers before the final paper.
