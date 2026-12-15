"""Run the one-round MoleculeNet benchmarks from a clean clone."""
import argparse
import sys
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from rdkit import RDLogger
import torch

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "code" / "diagnostics" / "five_runs"
sys.path[:0] = [str(RUNS), str(RUNS / "one_round")]
import mol_one as once
import moleculenet_common as common
import moleculenet_prepare as prep
from chem_edges import ChemicalEdges, DELTA_ARMS, DOUBLE_CUT_ARMS, MMP_ARMS
from run import WEIGHTS_HASH, weight_file

WORK = ROOT / "work"
URL = "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/"
DIGESTS = {
    "ESOL": "8c06a76f0c6487d29ab0f903e6a7a7139f189ab3c1178f159c8be8964602f189",
    "BBBP": "d07a38487aeac5cee5508413e468043ef3097451d2a112701c2d60be9ec6b662",
    "Tox21": "45d09792492ce049039dd24aa27b07fc79ce20c573187d4d90bcd178c0c0d360",
}
ARMS = {**once.ARMS, "C2": "ecfp_mmp2", "M1": "mmp_only", "M2": "mmp2_only"}


class CutInputs(once.original.Inputs):
    """Keep the same neighbors, reference labels and self loops for all six arms."""

    def __init__(self, smiles, folder, weights, fragments):
        super().__init__(smiles, folder, weights, fragments or "M1" in self.selected)
        if {"C2", "M2"}.intersection(self.selected):
            self.dual = ChemicalEdges(smiles, folder / "cache", True, mmp_max_cuts=2)
            if any(self.dual._pairs.get(k) != v for k, v in self.chem._pairs.items()):
                raise ValueError("Double-cut matching changed an existing single-cut pair.")
        self.checked = set()

    def graph(self, refs, queries, z, arm):
        if arm in once.ARMS.values():
            return super().graph(refs, queries, z, arm)
        # The original graph builder allocates 1539 columns for mmp_only and
        # populates only the first 1024. Mask those columns in M1 and M2.
        graph = super().graph(refs, queries, z, "mmp_only")
        features = graph.edge_attr.numpy()
        if arm not in DELTA_ARMS:
            features[:, :1024] = 0
        chem = self.dual if arm in DOUBLE_CUT_ARMS else self.chem
        ids = graph.node_ids
        src, dst = graph.edge_index.numpy()
        for i, (a, b) in enumerate(zip(src, dst)):
            if a != b and chem.transformation(ids[a], ids[b]) is not None:
                features[i, 1024:] = chem.features(ids[a], ids[b], arm)[1024:]
            if arm not in self.checked:
                np.testing.assert_array_equal(features[i], chem.features(ids[a], ids[b], arm))
        self.checked.add(arm)
        return graph


def make_model(arm, k, seed, device):
    # All MMP arms share C's parameterization, including the 515 fragment inputs.
    return once.net("ecfp_mmp" if arm in MMP_ARMS else arm, k, seed, device)


def prepare(task, local, folder):
    """Verify both the raw table and the exact scaffold split used in the study."""
    name = prep.SOURCE[task]
    cache = WORK / "inputs" / name
    if local is not None:
        content = (local / name).read_bytes()
    elif cache.exists():
        content = cache.read_bytes()
    else:
        print(f"Downloading {name}", flush=True)
        with urlopen(URL + name, timeout=90) as response:
            content = response.read()
    if sha256(content).hexdigest() != DIGESTS[task]:
        raise ValueError(f"SHA-256 mismatch for {name}. Check the pinned source {URL + name}")
    if not cache.exists() or local is not None:
        cache.write_bytes(content)
    (folder / name).write_bytes(content)
    prep.prepare(task)
    members = pd.read_csv(folder / task / "membership.csv")
    splits = pd.read_csv(ROOT / "results" / "fixed_splits.csv").set_index(["dataset", "split"])
    for code, label in (("T", "train"), ("V", "validation"), ("test", "test")):
        ids = sorted(members.loc[members.split.eq(code), "id"])
        digest = sha256(("\n".join(ids) + "\n").encode()).hexdigest()
        expected = splits.loc[(task, label)]
        if digest != expected["sha256_sorted_id_lines"] or len(ids) != expected["count"]:
            raise ValueError(f"{task} {label} split mismatch. Check the RDKit version.")


def score(tasks, args, output):
    """Check all blind prediction files before reading the held-out labels."""
    records = []
    for task in tasks:
        folder, endpoints, _, queries, _ = common.data(task)
        for arm in args.arms:
            for seed in args.seeds:
                path = folder / "predictions" / f"{arm}_{seed}.csv"
                pred = pd.read_csv(path).set_index("id").sort_index()
                if not (pred.index.equals(queries.index) and pred.index.is_unique
                        and np.isfinite(pred[endpoints].to_numpy()).all()
                        and pred.best_epoch.nunique() == 1):
                    raise ValueError(f"Inconsistent predictions in {path}")
                records.append((task, arm, seed, endpoints, pred))

    rows = []
    for task, arm, seed, endpoints, pred in records:
        truth = pd.read_csv(output / task / "sealed_truth.csv").set_index("id").sort_index()
        if not truth.index.equals(pred.index) or truth[endpoints].isna().all(axis=1).any():
            raise ValueError(f"Missing or inconsistent test labels for {task}")
        reg = task == "ESOL"
        value = common.metric(truth[endpoints].to_numpy(), pred[endpoints].to_numpy(), reg)
        rows.append((task, arm, seed, pred.best_epoch.iloc[0], len(pred),
                     "RMSE" if reg else "ROC-AUC", value))
    scores = pd.DataFrame(rows, columns=["dataset", "arm", "seed", "best_epoch", "n", "metric", "score"])
    scores.to_csv(output / "scores.csv", index=False)
    table = scores.groupby(["dataset", "arm", "metric", "n"]).score.agg(["mean", "std"])
    table.to_csv(output / "summary.csv")
    print(table.round(5).to_string(na_rep="-"))
    print(f"Test scores and per-seed outputs in {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=[*prep.SOURCE, "all"], default="ESOL")
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=["C"])
    parser.add_argument("--seeds", nargs="+", type=int, choices=prep.SEEDS, default=[11])
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--input-dir", type=Path, help="Offline folder with the original DeepChem tables")
    parser.add_argument("--weights", type=Path, help="Local copy of the frozen contextpred.pth")
    args = parser.parse_args()
    if len(set(args.arms)) != len(args.arms) or len(set(args.seeds)) != len(args.seeds):
        parser.error("Specify each arm and seed only once.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Use --device cpu.")
    RDLogger.DisableLog("rdApp.*")
    torch.set_num_threads(2)
    inputs = WORK / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    weights = weight_file(args.weights, inputs)
    if sha256(weights.read_bytes()).hexdigest() != WEIGHTS_HASH:
        raise ValueError("SHA-256 mismatch for contextpred.pth")

    # Never reuse a checkpoint from a different invocation or protocol.
    output = WORK / "moleculenet" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output.mkdir(parents=True)
    prep.DATA = common.DATA = output
    prep.SEEDS = once.original.SEEDS = args.seeds
    tasks = list(prep.SOURCE) if args.task == "all" else [args.task]
    for task in tasks:
        prepare(task, args.input_dir, output)

    # Keep the original fit loop and rebuild inputs from SMILES instead of old caches.
    CutInputs.selected = set(args.arms)
    once.original.ARMS = ARMS
    once.original.Inputs = CutInputs
    once.original.net = make_model
    once.original.LocalEvaluation = once.OneEvaluation
    for task in tasks:
        once.original.run(task, args.arms, weights, args.device)
    score(tasks, args, output)


if __name__ == "__main__":
    main()
