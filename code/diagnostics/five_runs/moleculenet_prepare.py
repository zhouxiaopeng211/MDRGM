"""Freeze a label-independent scaffold split and separate evaluation labels before fitting."""
from hashlib import sha256
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from encoder import _batch_graphs

DATA = HERE / "moleculenet_data"
SOURCE = {"ESOL": "delaney-processed.csv", "BBBP": "BBBP.csv", "Tox21": "tox21.csv.gz"}
REGRESSION = "measured log solubility in mols per litre"
SEEDS = [11, 22, 33, 44, 55]


def fixed_bank(ids):
    ids = sorted(ids)
    return sorted(np.random.default_rng(2026).choice(ids, min(len(ids), 96), replace=False).tolist())


def prepare(task):
    path = DATA / SOURCE[task]
    raw = pd.read_csv(path)
    endpoints = [REGRESSION] if task == "ESOL" else ["p_np"] if task == "BBBP" else list(raw.columns[:12])
    rows, excluded = [], []
    for row, record in raw.iterrows():
        mol = Chem.MolFromSmiles(str(record.smiles).strip())
        if mol is None or mol.GetNumHeavyAtoms() == 0:
            excluded.append((row, "invalid_structure"))
            continue
        smiles = Chem.MolToSmiles(mol, isomericSmiles=True)
        ident = sha256(smiles.encode()).hexdigest()
        # All methods get the same structures the frozen ContextPred encoder supports.
        try:
            _batch_graphs([(ident, smiles)])
        except ValueError:
            excluded.append((row, "unsupported_ContextPred_atom_or_bond"))
            continue
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        rows.append([ident, smiles, scaffold, row, *record[endpoints].tolist()])
    table = pd.DataFrame(rows, columns=["id", "smiles", "scaffold", "source_row", *endpoints])
    grouped = table.groupby("id", sort=True)
    info = grouped[["smiles", "scaffold"]].first()
    if task == "ESOL":
        labels = grouped[endpoints].mean()
    else:
        # Keep the non-conflicting binary measurement for each endpoint separately.
        labels = grouped[endpoints].max().where(grouped[endpoints].nunique().le(1))
    info = info.loc[labels.dropna(how="all").index].copy()
    groups = [sorted(g.index) for _, g in info.groupby("scaffold", sort=True)]
    groups.sort(key=lambda group: (-len(group), group[0]))
    n = len(info)
    train, val, test = [], [], []
    for group in groups:
        if len(train) + len(group) <= int(.8 * n):
            train.extend(group)
        elif len(val) + len(group) <= int(.1 * n):
            val.extend(group)
        else:
            test.extend(group)
    assert len(set(train) | set(val) | set(test)) == n
    info["split"] = ""
    for name, ids in (("T", train), ("V", val), ("test", test)):
        info.loc[ids, "split"] = name
    assert info.groupby("scaffold").split.nunique().eq(1).all()
    folder = DATA / task
    folder.mkdir(exist_ok=True)
    info.to_csv(folder / "membership.csv")
    info.drop(columns="scaffold").loc[train+val].join(labels).to_csv(folder / "development.csv")
    info.loc[test, ["smiles"]].to_csv(folder / "queries.csv")
    labels.loc[test].to_csv(folder / "sealed_truth.csv")
    references = fixed_bank(train)
    pd.DataFrame({"id":references}).to_csv(folder / "anchors.csv", index=False)
    pd.DataFrame(excluded, columns=["source_row","reason"]).to_csv(folder / "excluded.csv", index=False)
    table[["id","source_row"]].to_csv(folder / "source_rows.csv", index=False)
    meta = dict(dataset=task, raw_sha256=sha256(path.read_bytes()).hexdigest(), source=SOURCE[task],
                raw_n=len(raw), valid_observed_unique=n, n_train=len(train), n_validation=len(val),
                n_test=len(test), n_anchors=len(references), endpoints=endpoints, seeds=SEEDS)
    meta["split_files_sha256"] = {name: sha256((folder/name).read_bytes()).hexdigest()
                                  for name in ("membership.csv","development.csv","queries.csv","anchors.csv")}
    (folder/"manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    print(task, len(train), len(val), len(test), flush=True)

if __name__=="__main__":
    RDLogger.DisableLog("rdApp.*")
    for task in SOURCE:
        prepare(task)
