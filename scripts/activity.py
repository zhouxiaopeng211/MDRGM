"""Run the fixed-split activity benchmarks from a clean clone."""
import argparse
import json
import sys
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "code" / "diagnostics" / "five_runs"
sys.path[:0] = [str(RUNS), str(RUNS / "one_round")]
import activity_graph as protocol
from restore_activity import INPUTS, URLS
from data import prepare_data, _OFFICIAL_URL

TARGETS = {"GR": "CHEMBL2034_Ki", "GSK3B": "CHEMBL262_Ki",
           "H1": "CHEMBL231_Ki", "MDM2": "CHEMBL5023_Ki"}
ARMS = {"A": "scalar", "B": "ecfp_delta", "C": "ecfp_mmp",
        "C2": "ecfp_mmp2", "M1": "mmp_only", "M2": "mmp2_only"}
WORK = ROOT / "work"


def acquire(key, local):
    """Check the pinned digest before storing a table or loading the encoder."""
    name = key if key.endswith(".pth") else key + ".csv"
    dest = WORK / "inputs" / name
    url = URLS.get(key, f"{_OFFICIAL_URL}/{name}")
    if local is not None:
        source = local / name
        if not source.exists() and key == TARGETS["MDM2"]:
            source = local / "CHEMBL5023_prepared.csv"
        content = source.read_bytes()
    elif dest.exists():
        content = dest.read_bytes()
    else:
        print(f"Downloading {name}", flush=True)
        with urlopen(url, timeout=90) as response:
            content = response.read()
    if sha256(content).hexdigest() != INPUTS[key]:
        raise ValueError(f"SHA-256 mismatch for {name}. Check the pinned source {url}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists() or local is not None:
        dest.write_bytes(content)
    return dest


def verify_split(name, folder):
    """Stop before fitting if molecular identity or assignment has changed."""
    dev = pd.read_csv(folder / "development.csv", usecols=["id", "split"])
    queries = pd.read_csv(folder / "test_queries.csv", usecols=["id"])
    groups = {"train": dev.loc[dev.split.eq("train"), "id"],
              "validation": dev.loc[dev.split.eq("val"), "id"], "test": queries.id}
    expected = pd.read_csv(ROOT / "results" / "fixed_splits.csv").set_index(["dataset", "split"])
    for split, ids in groups.items():
        row = expected.loc[("GSK3β" if name == "GSK3B" else name, split)]
        digest = sha256(("\n".join(sorted(ids)) + "\n").encode()).hexdigest()
        if len(ids) != row["count"] or digest != row["sha256_sorted_id_lines"]:
            raise ValueError(f"{name} {split} split mismatch. Check the RDKit version.")


def score(targets, args, inputs, folder):
    """Validate all frozen predictions before opening any test labels."""
    records = []
    keys = ["id", "source_row"]
    for name, target in targets.items():
        data = inputs / target
        queries = pd.read_csv(data / "test_queries.csv")[keys]
        for label in args.arms:
            arm = ARMS[label]
            for seed in args.seeds:
                run = folder / target / arm / f"s{seed}"
                receipt = json.loads((run / "receipt.json").read_text())
                pred = pd.read_csv(run / "predictions.csv")
                if not (pred[keys].equals(queries) and np.isfinite(pred.prediction).all()
                        and pred.arm.eq(arm).all() and pred.seed.eq(seed).all()
                        and pred.target.eq(target).all() and queries.id.is_unique
                        and receipt["checkpoint_sha256"] == protocol.digest(run / "best.pt")):
                    raise ValueError(f"Inconsistent predictions in {run}")
                records.append((name, label, seed, pred, data))
    rows = []
    for name, label, seed, pred, data in records:
        truth = pd.read_csv(data / "test_truth.csv")
        paired = pred.merge(truth, on=keys, how="left", validate="one_to_one")
        if not (np.isfinite(paired.pki).all() and paired.cliff_mol.isin([0, 1]).all()):
            raise ValueError(f"Missing test labels for {name}")
        cliff = paired[paired.cliff_mol.eq(1)]
        for cohort, group in (("all", paired), ("cliff", cliff)):
            rmse = np.sqrt(np.mean((group.prediction - group.pki) ** 2))
            rows.append((name, label, seed, cohort, len(group), rmse))
    scores = pd.DataFrame(rows, columns=["target", "arm", "seed", "cohort", "n", "rmse"])
    scores.to_csv(folder / "scores.csv", index=False)
    table = scores.groupby(["target", "arm", "cohort", "n"]).rmse.agg(["mean", "std"])
    table.to_csv(folder / "summary.csv")
    print(table.round(5).to_string(na_rep="-"))
    print(f"Test RMSE (pKi) and per-seed outputs in {folder}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=[*TARGETS, "all"], default="GR")
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=["C"])
    parser.add_argument("--seeds", nargs="+", type=int, choices=protocol.SEEDS, default=[11])
    parser.add_argument("--rounds", type=int, choices=[1, 2], default=1)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--input-dir", type=Path, help="Offline folder with target CSVs and contextpred.pth")
    args = parser.parse_args()
    if len(set(args.arms)) != len(args.arms) or len(set(args.seeds)) != len(args.seeds):
        parser.error("Specify each arm and seed only once.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Use --device cpu.")
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if args.rounds == 1:
        from activity_one import fresh, OneEvaluation
        protocol.fresh, protocol.LocalEvaluation = fresh, OneEvaluation

    targets = TARGETS if args.target == "all" else {args.target: TARGETS[args.target]}
    inputs = acquire("contextpred.pth", args.input_dir).parent
    for name, target in targets.items():
        prepare_data(acquire(target, args.input_dir), target, inputs / target, seed=2026)
        verify_split(name, inputs / target)

    # Training and model selection consume only training and validation labels.
    # Device-specific dropout streams can select different checkpoints.
    out = WORK / "activity" / args.device
    label = f"round{args.rounds}"
    for stage in ("fit", "predict"):
        for target in targets.values():
            config = argparse.Namespace(target=target, root=inputs, out=out, label=label,
                                        arms=[ARMS[a] for a in args.arms], seeds=args.seeds,
                                        device=args.device, stage=stage, dev=None)
            protocol.run(config, work=inputs / target)
    score(targets, args, inputs, out / label)


if __name__ == "__main__":
    main()
