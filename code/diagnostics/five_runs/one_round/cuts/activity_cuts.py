"""Matched one-round ablation on four activity targets, with blind prediction."""
from argparse import Namespace
from pathlib import Path
import json
import os
import sys
import time

import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ONE = HERE.parent
sys.path.insert(0, str(ONE))
import activity_one as single
from activity_one import DATA, original, OneEvaluation, fresh

ARMS = ["ecfp_mmp", "ecfp_mmp2", "mmp_only", "mmp2_only"]
SEEDS = original.SEEDS
NAMES = dict(zip(("CHEMBL2034_Ki","CHEMBL262_Ki","CHEMBL231_Ki","CHEMBL5023_Ki"), ("GR","GSK3β","H1","MDM2")))


def setup():
    # Reuse the original one-round forward and the same local mmpdb release.
    vendor = str(ONE/"vendor")
    sys.path.insert(0, vendor)
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [vendor,os.getenv("PYTHONPATH")]))
    original.fresh = fresh
    original.LocalEvaluation = OneEvaluation
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def run():
    setup()
    assert torch.cuda.is_available()
    begin = time.monotonic()
    # Complete all validation-based model selection before predicting test queries.
    for stage in ["fit","predict"]:
        for target in NAMES:
            work = DATA/target
            prev = ONE/"activity"/target
            ref = pd.read_csv(prev/"reference_ids.csv").id.tolist()
            old = json.loads((prev/"ecfp_mmp/s11/receipt.json").read_text())
            assert original.digest(work/"development.csv")==old["development_sha256"]
            assert original.digest(work/"test_queries.csv")==old["queries_sha256"]
            train = pd.read_csv(work/"development.csv").query("split=='train'").set_index("id")
            assert original.references(train)==ref and len(ref)==96
            args = Namespace(target=target,stage=stage,root=DATA,dev=None,out=HERE,
                             label="activity",arms=ARMS,seeds=SEEDS,device="cuda")
            print("BEGIN",stage,target,round(time.monotonic()-begin,1),flush=True)
            original.run(args,work=work)
            print("END",stage,target,round(time.monotonic()-begin,1),flush=True)


if __name__ == "__main__":
    run()
