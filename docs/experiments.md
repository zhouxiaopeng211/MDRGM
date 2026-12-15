# Reproducing the MDRGM experiments

[Overview](../README.md) · [中文说明](../README.zh-CN.md) · [Reference results](../results/README.md)

## Environment

Start at the repository root with Python 3.12 in a new environment. Use a CUDA-enabled PyTorch build for comparison with the archived neural network runs. The local verification environment used PyTorch 2.10.0+cu128, RDKit 2026.03.6, NumPy 2.5.3, pandas 3.0.5 and mmpdb 3.1.6.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python code/run.py inspect --work work/inspect
```

The offline tests use synthetic node features and labels. They check query masking, message direction, the number of graph scoring and message operations, batched evaluation, fingerprint direction and consistency of the archived scores with both READMEs. The last command displays one real fragment substitution using local RDKit and mmpdb.

## Main experiment

A quick run defaults to the C model, one seed and CPU. The first command runs GR and the second runs ESOL.

```bash
python scripts/activity.py
python scripts/moleculenet.py
```

For the full A/B/C comparison on a CUDA device, run both commands below. A complete run fits 105 models across seven tasks. Each seed changes training randomness while the split stays fixed.

```bash
python scripts/activity.py --target all --arms A B C --seeds 11 22 33 44 55 --rounds 1 --device cuda
python scripts/moleculenet.py --task all --arms A B C --seeds 11 22 33 44 55 --device cuda
```

Select one activity dataset with `--target GR`, `GSK3B`, `H1` or `MDM2`. Select one general task with `--task ESOL`, `BBBP` or `Tox21`. CPU runs are supported. Device-specific random streams can change the best validation epoch even with the same integer seed. Library versions and hardware can also affect the last digits.

| Output directory | Contents |
| --- | --- |
| `work/inputs/` | Local input cache and prepared activity splits |
| `work/activity/<device>/round1/` | Activity checkpoints, training histories, receipts, predictions and scores |
| `work/moleculenet/<timestamp>/` | Prepared scaffold splits, checkpoints, predictions and scores for that invocation |

Read `scores.csv` for each seed and `summary.csv` for the mean and sample standard deviation. A single seed has no sample standard deviation. Activity runs can reuse matching checkpoints and replace the two summary files with the selected run set. To force a clean rerun, use a fresh checkout or move the corresponding local run directory aside. The checked-in [results](../results/) are independent of these outputs.

## Structural ablations

| CLI name | Internal mode | Whole-molecule difference | Fragment rule |
| --- | --- | --- | --- |
| A | `scalar` | No | None |
| B | `ecfp_delta` | Yes | None |
| **C** | `ecfp_mmp` | Yes | Single cut |
| C2 | `ecfp_mmp2` | Yes | Up to two cuts |
| M1 | `mmp_only` | No | Single cut |
| M2 | `mmp2_only` | No | Up to two cuts |

The two-cut setting retains single-cut pairs and allows transformations with two attachment points. Coverage counts a query when at least one incoming **direct reference edge** has an encodable match. Neighbour selection is unchanged. To run the fragment study on two datasets, use the following commands. Replace each dataset name with `all` for the full panel.

```bash
python scripts/activity.py --target GR --arms C C2 M1 M2 --seeds 11 22 33 44 55 --device cuda
python scripts/moleculenet.py --task ESOL --arms C C2 M1 M2 --seeds 11 22 33 44 55 --device cuda
```

The activity runner also accepts `--rounds 2` for the earlier model that recomputes edge scores. For the general tasks the portable runner implements one round. Both round counts are available in the [seed-level archive](../results/rounds_paired_seeds.csv).

## Input sources

First use downloads the chosen inputs. The runners compare SHA-256 digests before training and check the sorted molecule IDs of all three splits against [fixed_splits.csv](../results/fixed_splits.csv). A mismatch stops the run. Compare the original files, line endings and RDKit version before continuing. The two input hash lists live in [restore_activity.py](../code/diagnostics/five_runs/one_round/restore_activity.py) and [moleculenet.py](../scripts/moleculenet.py).

| Dataset | Train | Validation | Test | Source and offline filename |
| --- | ---: | ---: | ---: | --- |
| GR | 478 | 120 | 152 | [MoleculeACE v3.0.0](https://github.com/molML/MoleculeACE/blob/v3.0.0/MoleculeACE/Data/benchmark_data/CHEMBL2034_Ki.csv) · `CHEMBL2034_Ki.csv` |
| GSK3β | 546 | 137 | 173 | [MoleculeACE v3.0.0](https://github.com/molML/MoleculeACE/blob/v3.0.0/MoleculeACE/Data/benchmark_data/CHEMBL262_Ki.csv) · `CHEMBL262_Ki.csv` |
| H1 | 620 | 156 | 197 | [MoleculeACE v3.0.0](https://github.com/molML/MoleculeACE/blob/v3.0.0/MoleculeACE/Data/benchmark_data/CHEMBL231_Ki.csv) · `CHEMBL231_Ki.csv` |
| MDM2 | 365 | 92 | 118 | [MTAC](https://github.com/Mohammed0700/MTAC-Activity-Cliffs/blob/a8c12cf28bcc224669905bb90a1d6f8e13821e33/Data/CHEMBL5023_prepared.csv) · `CHEMBL5023_prepared.csv` or `CHEMBL5023_Ki.csv` |
| ESOL | 893 | 111 | 113 | [DeepChem](https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/delaney-processed.csv) · `delaney-processed.csv` |
| BBBP | 1,572 | 196 | 197 | [DeepChem](https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/BBBP.csv) · `BBBP.csv` |
| Tox21 | 6,258 | 782 | 783 | [DeepChem](https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/tox21.csv.gz) · `tox21.csv.gz` |

Both runners use the frozen [ContextPred GIN checkpoint](https://github.com/snap-stanford/pretrain-gnns/blob/master/chem/model_gin/contextpred.pth). For offline training, place `contextpred.pth` and the required files above in a local directory such as `work/offline/`. Keep the downloaded bytes unchanged, including the gzip container for Tox21.

```bash
python scripts/activity.py --target GR --input-dir work/offline
python scripts/moleculenet.py --task ESOL --input-dir work/offline --weights work/offline/contextpred.pth
```

## Evaluation and masking

**Activity data.** The source test membership is held out. The [preparation code](../code/data.py) checks identities and draws a validation subset from the development pool with seed 2026. The test cliff subset uses the source `cliff_mol` flag. This flag is only used for evaluation.

**General properties.** The [MoleculeNet preparation code](../code/diagnostics/five_runs/moleculenet_prepare.py) groups molecules by Murcko scaffold, keeps scaffolds disjoint across splits and targets an 80/10/10 ratio. Missing endpoint labels are excluded from the corresponding losses and metrics. Tox21 uses the mean ROC-AUC over evaluable endpoints.

**Training.** Each epoch samples about 20% of the training molecules as queries and up to 96 other training molecules as measured references. The node input for each single-target query contains a 300-dimensional frozen GIN embedding and two zeros. Visible references carry their property and a visibility bit. Tox21 uses a value and a mask for each of its 12 endpoints. Regression targets are standardized with training statistics. The model uses Adam at 0.001, one optimizer step per epoch, at most 100 epochs and patience 15. The loss is MSE for regression and binary cross-entropy with logits for classification.

**Validation and test.** Both use the same fixed bank of 96 training molecules sampled with seed 2026. Each query receives messages in its own two-hop neighbourhood. It cannot send messages to other molecules. Validation selects checkpoints. The scoring functions check prediction identities before reading the saved test labels. These splits have been inspected in prior experiments. The five runs measure training variability on the same split.

## Implementation map

- [Node encoder](../code/encoder.py) loads the frozen 300-dimensional GIN. [Episode construction](../code/episodes.py) limits label visibility and builds directed edges.
- [Edge features](../code/chem_edges.py) use radius-2, 1,024-bit binary Morgan fingerprints without chirality. For reference → receiver, subtract the reference bits from the receiver bits. The 515 additional MMP entries consist of a match flag, two hydrogen indicators and two 256-bit fragment fingerprints. Missing matches leave the fragment block zero.
- [One-round forward](../code/diagnostics/five_runs/one_round/mol_one.py) averages normalized Tanimoto and learned eight-view cosine weights. Two [message layers](../code/model.py) use the same scalar weights. Each layer projects the edge features to 64 channels and applies `1 + tanh(projection)` as a channel-wise multiplier. The prediction head receives a residual sum of the initial projection and the transformed graph output.
- [Activity training](../code/diagnostics/five_runs/activity_graph.py) and [MoleculeNet training](../code/diagnostics/five_runs/moleculenet_relation.py) implement the shared evaluation protocol. Use the two scripts above as entry points. The earlier `code/run.py train` and `RelationRegressor.forward` retain the older two-round path.
- The [baseline and diagnostic sources](../code/diagnostics/five_runs/) are retained for inspection. Some historical entry points expect local caches or run receipts. The [GSL-MPP adapter](../code/diagnostics/original_gsl.py) additionally needs PyTorch Geometric and the [pinned upstream source](https://github.com/zby961104/GSL-MPP/tree/e4d248006b8578967b94ebe8740a04832f470c5c). The baseline scores are project evaluations with matched splits, including a query-isolated adaptation of GSL-MPP. The portable commands cover MDRGM and its edge variants.
