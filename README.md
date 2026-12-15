# MDRGM

**Molecular property prediction with molecular difference relation graphs**

[简体中文](README.zh-CN.md) · [Run the experiments](docs/experiments.md) · [Benchmark table](results/benchmarks.csv) · [Ablations](results/README.md) · [MIT License](LICENSE)

Two close neighbours can have similar fingerprint scores and carry very different substitutions. At an **activity cliff**, even a small structural change can accompany a large shift in measured activity. MDRGM asks whether telling the model *what changed* helps it choose which information to take from each neighbour.

![MDRGM builds a directed graph from molecular features and pairwise changes, masks query properties during training and predicts from measured references at test time.](assets/architecture.svg)

## How the model works

Each molecule is a node. Each directed edge points from a measured reference to a receiver. The model chooses up to ten references by Tanimoto similarity and uses two message-passing layers, so a reference can also carry information from its own neighbours.

| Variant | Information available on each edge | What it tests |
| --- | --- | --- |
| A | Scalar similarity weight | How far can similarity alone take us? |
| B | A + signed difference between whole-molecule fingerprints | Does the direction of structural change help? |
| **C · MDRGM** | B + matched molecular pair (MMP) features when available | Do explicit fragment replacements add information? |

For a reference → query edge, B subtracts the reference fingerprint from the query fingerprint. C also encodes the original and replacement fragments when a single cut identifies a shared core. If no match exists, the fingerprint difference remains available. The differences modulate individual channels of each incoming message.

**One round, two layers.** The main model scores the selected edges once per forward pass. Both layers share those scalar weights and learn separate transformations of the structural differences. See the [forward pass](code/diagnostics/five_runs/one_round/mol_one.py), [edge features](code/chem_edges.py) and [message layers](code/model.py).

## Results

### Activity cliffs

Lower RMSE in pKi units is better. Columns A–C use exactly the same cliff queries. The last column gives C on the full test split, including non-cliff molecules. Values are mean ± sample standard deviation over five seeds.

| Target | Cliff / test | A · cliff | B · cliff | C · cliff | C · full test |
| --- | ---: | ---: | ---: | ---: | ---: |
| GR | 52 / 152 | 0.9181 ± 0.0292 | 0.8990 ± 0.0298 | **0.8941 ± 0.0295** | 0.7776 ± 0.0328 |
| GSK3β | 32 / 173 | 0.9338 ± 0.0187 | **0.8842 ± 0.0132** | 0.8910 ± 0.0221 | 0.8059 ± 0.0195 |
| H1 | 48 / 197 | 1.0063 ± 0.0241 | **0.9501 ± 0.0292** | 0.9689 ± 0.0346 | 0.7889 ± 0.0143 |
| MDM2 | 52 / 118 | 1.3426 ± 0.0156 | 0.9921 ± 0.0252 | **0.9501 ± 0.0232** | 0.8307 ± 0.0032 |

C reduced mean cliff RMSE relative to A on all four targets. The extra MMP features improved on B for GR and MDM2. B performed better on GSK3β and H1. Bold marks the lowest mean among A–C on each cliff subset.

### General molecular properties

| Dataset | Metric | A | B | C · MDRGM |
| --- | --- | ---: | ---: | ---: |
| ESOL | RMSE ↓ | 1.4631 ± 0.0388 | 1.2993 ± 0.0229 | **1.2816 ± 0.0187** |
| BBBP | ROC-AUC ↑ | 0.8614 ± 0.0071 | 0.8988 ± 0.0096 | **0.9026 ± 0.0058** |
| Tox21 | Macro ROC-AUC ↑ | 0.6960 ± 0.0072 | **0.7574 ± 0.0038** | 0.7541 ± 0.0029 |

The [full table](results/benchmarks.csv) includes kNN, GIN, SchNet, D-MPNN and GSL-MPP. These are project runs on fixed splits. For example, kNN obtained lower cliff RMSE on GR than C, and D-MPNN led on H1. The [coverage analysis](results/README.md) documents how often fragment matching was possible.

## Quick start

Use Python 3.12 in a fresh environment. Clone the repository, install the dependencies and inspect a single example edge locally.

```bash
git clone https://github.com/zhouxiaopeng211/MDRGM.git
cd MDRGM
python -m pip install -r requirements.txt
python code/run.py inspect --work work/inspect
```

The example shows a methyl → chlorine replacement and the fingerprint bits gained and lost. Run a benchmark with the default seed 11 on CPU using either command.

```bash
python scripts/activity.py --target GR --arms C
python scripts/moleculenet.py --task ESOL --arms C
```

The runners download the selected benchmark and frozen GIN weights on first use, verify input hashes and write outputs under `work/`. The reported runs used CUDA. CPU runs can select different checkpoints. See [experiment instructions](docs/experiments.md) for offline inputs, the five-seed commands, split checks, and the single- versus double-cut comparison.

## License and sources

The original MDRGM source code is available under the [MIT License](LICENSE).

This project builds on [GSL-MPP](https://github.com/zby961104/GSL-MPP), [pretrain-gnns](https://github.com/snap-stanford/pretrain-gnns), [RDKit](https://github.com/rdkit/rdkit) and [mmpdb](https://github.com/rdkit/mmpdb). Third-party software, [datasets and pretrained weights](docs/experiments.md#input-sources) remain subject to their respective terms.
