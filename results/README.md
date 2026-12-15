# Reading the results

[English](../README.md) · [中文说明](../README.zh-CN.md) · [Experiment commands](../docs/experiments.md)

Start with **[benchmarks.csv](benchmarks.csv)**. Each row gives one model on one evaluation cohort, the five individual scores and their mean and sample standard deviation. The 88 rows cover eight methods across seven full test splits and four activity-cliff subsets. The five seed columns for deterministic kNN contain identical scores.

| File | Question it answers |
| --- | --- |
| [benchmarks.csv](benchmarks.csv) | How do one-round A, B and C compare with kNN, GIN, SchNet, D-MPNN and the GSL-MPP adaptation? |
| [fixed_splits.csv](fixed_splits.csv) | Do the molecule counts and SHA-256 digests of the reconstructed splits agree? |
| [rounds_comparison.csv](rounds_comparison.csv) | What changes when the graph is scored once versus twice? |
| [rounds_paired_seeds.csv](rounds_paired_seeds.csv) | What did each seed score with one round (`score`) and two rounds (`two_round`)? |
| [cuts_coverage.csv](cuts_coverage.csv) | How many queries and direct edges have a matched fragment transformation? |
| [cuts_comparison.csv](cuts_comparison.csv) | What happens when a second cut is allowed, with and without fingerprint differences? |
| [cuts_all_scores.csv](cuts_all_scores.csv) | Which seeds, validation scores and selected epochs produced the fragment comparison? |

## Single versus double cut

All rows below use the same cliff queries and one graph scoring round. **Covered** means the query has at least one incoming reference edge with a usable MMP transformation. An extra eligible edge can reach an already covered query. C2 allows up to two cuts and retains the single-cut matches used by C.

| Target | Cliff queries | Covered by C | Covered by C2 | Newly covered | C RMSE ↓ | C2 RMSE ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GR | 52 | 33 | 34 | 1 | 0.8941 | 0.8950 |
| GSK3β | 32 | 15 | 18 | 3 | 0.8910 | 0.8963 |
| H1 | 48 | 23 | 27 | 4 | 0.9689 | 0.9590 |
| MDM2 | 52 | 24 | 24 | 0 | 0.9501 | 0.9443 |

Allowing a second cut reached eight additional queries across the four cliff subsets. Mean RMSE fell on H1 and MDM2 and rose on GR and GSK3β. The main comparison retains C throughout. Very small subgroups such as the one newly covered GR query have limited interpretability.

## Column guide

- `all` and `cliff` denote the full test set and its activity-cliff subset. The latter is included in the former.
- `cliff_both`, `cliff_new`, `cliff_neither` and `cliff_any` refer to coverage under both rules, newly under the expanded rule, under neither rule, and under at least one rule. `cliff_extra_edge` counts queries gaining one or more matching edges.
- The original round comparison files retain Chinese labels. `全部` means all, `悬崖` means cliff, `悬崖有覆盖` means covered cliff and `悬崖无覆盖` means uncovered cliff. `主表` denotes activity data and `通用性质` denotes general properties.
- `delta_one_minus_two` and `delta_double_minus_single` are signed differences in the named order. A negative difference favours the first term for RMSE. A positive difference favours it for ROC-AUC.
- The `n` column counts molecules. The standard deviations describe the five seed-level scores on fixed data. These files contain aggregate metrics and split digests only.
