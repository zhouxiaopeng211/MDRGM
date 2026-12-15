"""Four activity tasks, one graph round, two message layers. No scoring here."""
from argparse import ArgumentParser, Namespace
from pathlib import Path
from types import MethodType
import json
import time
import os
import sys

import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
DATA = HERE / "activity_data"
sys.path.insert(0, str(BASE))
import activity_graph as original
from mol_one import forward, OneEvaluation

ORIGINAL_FRESH = original.fresh
ARMS = ["scalar", "ecfp_delta", "ecfp_mmp"]


def fresh(seed, arm, device):
    # Preserve the initial values of every shared parameter, including the head.
    model = ORIGINAL_FRESH(seed, arm, device)
    del model.second_graph
    model.forward = MethodType(forward, model)
    return model


def run(targets, device, stages):
    # Only this process uses the ablated callables. Keep sampling, selection and
    # saved receipts in the same format as the unmodified study runner.
    original.fresh = fresh
    original.LocalEvaluation = OneEvaluation
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    for stage in stages:
        for target in targets:
            before = time.monotonic()
            work = DATA / target
            old = BASE / "strict_graph_cuda" / target
            expected = json.loads((old/"scalar/s11/receipt.json").read_text())
            assert original.digest(work/"development.csv") == expected["development_sha256"]
            assert original.digest(work/"test_queries.csv") == expected["queries_sha256"]
            train = pd.read_csv(work/"development.csv").query("split=='train'").set_index("id")
            assert original.references(train) == pd.read_csv(old/"reference_ids.csv").id.tolist()
            args = Namespace(target=target, stage=stage, root=DATA, dev=None, out=HERE,
                             label="activity", arms=ARMS, seeds=original.SEEDS, device=device)
            print("START", stage, target, device, flush=True)
            original.run(args, work=work)
            print("DONE", stage, target, round(time.monotonic()-before,1), flush=True)


if __name__ == "__main__":
    # mmpdb is a project-local package. Its own subprocess inherits PYTHONPATH.
    if (HERE/"vendor").is_dir():
        vendor = str(HERE/"vendor")
        sys.path.insert(0, vendor)
        os.environ["PYTHONPATH"] = os.pathsep.join(filter(None,[vendor,os.getenv("PYTHONPATH")]))
    parser = ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--targets", nargs="+", choices=original.TASKS, default=list(original.TASKS))
    parser.add_argument("--stages", nargs="+", choices=["fit","predict"], default=["fit","predict"])
    args = parser.parse_args()
    run(args.targets, args.device, args.stages)
