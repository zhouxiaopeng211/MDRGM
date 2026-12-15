"""用固定版本的作者 GSL-MPP 源码，在项目的开发划分上训练单任务回归。"""
import argparse
import ast
from contextlib import redirect_stdout
from hashlib import sha256
import inspect
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import AllChem
import torch
from torch_geometric.data import Batch
import torch_geometric

COMMIT = "e4d248006b8578967b94ebe8740a04832f470c5c"
HERE = Path(__file__).resolve().parent
TARGETS = {"CHEMBL2034_Ki": "gr-validation-neighbors", "CHEMBL262_Ki": "gsk-threshold-confirm",
           "CHEMBL231_Ki": "h1-threshold-confirm"}


def example_config(source):
    # 只读取官方示例的字典，避免导入 example.py 时触发 BBBP 训练。
    values = {}
    for node in ast.parse((source / "example.py").read_text(encoding="utf8")).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in ("BasicParamList", "SpecificParamList"):
                values[node.targets[0].id] = ast.literal_eval(node.value)
    return {**values["BasicParamList"], **{k: v[0] for k, v in values["SpecificParamList"].items()}}


def prepare_adjacency(smiles, opt, device, folder):
    # 作者对所有分子对逐格计算 Tanimoto。在 CPU 批量计算完全相同的行以避免逐标量 GPU 传输。
    # 另取十个真实分子与作者原函数对照，逐元素核对指纹、临界值筛边与行归一化。
    from Models.GslMol.relation import FpSimNet
    fprints = [AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(s), 2, nBits=1024) for s in smiles]

    def matrix(fps):
        scores = np.array([DataStructs.BulkTanimotoSimilarity(fp, fps) for fp in fps])
        scores[scores < opt.args["init_adj_epsilon"]] = 0
        x = torch.tensor(scores, dtype=torch.float32)
        return x / x.sum(1, keepdim=True).clamp_min(1e-12)

    sample = SimpleNamespace(opt=opt, device=torch.device("cpu"), init_adj_file=folder / "parity_adj.pt")
    expected = FpSimNet.build_init_adj(sample, smiles[:10], 2, 1024)
    torch.testing.assert_close(matrix(fprints[:10]), expected, rtol=0, atol=1e-7)
    torch.save(matrix(fprints).to(device), folder / "init_adj.pt")


def scheduler(trainer):
    from TrainingFramework.Scheduler import PolynomialDecayLR
    if "verbose" in inspect.signature(torch.optim.lr_scheduler.LRScheduler.__init__).parameters:
        return trainer.BuildScheduler()
    # 新版 PyTorch 移除了 verbose 参数。保留作者的 get_lr、步序与全部超参。
    o = trainer.opt.args
    sched = PolynomialDecayLR.__new__(PolynomialDecayLR)
    sched.warmup_updates, sched.tot_updates = o["WarmupEpoch"], o["LRMaxEpoch"]
    sched.lr, sched.power, sched.end_lr = 10 ** -o["lr"], o["Power"], o["EndLR"]
    torch.optim.lr_scheduler.LRScheduler.__init__(sched, trainer.optimizer)
    return sched


def run_target(source, target, root, flags, seed, include_heldout=False):
    from TrainingFramework.Featurizer import PyGGraphFeaturizer
    from TrainingFramework.ProcessControllers import Configs, RelationTrainer, EarlyStopController
    work = root / TARGETS[target]
    dev = pd.read_csv(work / "development.csv").sort_values("id").reset_index(drop=True)
    structures = pd.read_csv(work / "structures.csv", usecols=["id", "smiles"]).set_index("id").smiles
    assert dev.id.is_unique and set(dev.split) == {"train", "val"}
    if include_heldout:
        # 这个整图试验只加入官方测试的结构：不打开真值表，不对这些节点评分。
        heldout = pd.read_csv(work / "test_queries.csv", usecols=["id"]).drop_duplicates().sort_values("id")
        assert not set(dev.id).intersection(heldout.id)
        dev = pd.concat([dev, heldout.assign(split="unlabeled_structure", pki=np.nan)], ignore_index=True)
    smiles = structures.loc[dev.id].tolist()
    train_rows = np.flatnonzero(dev.split == "train")
    val_rows = np.flatnonzero(dev.split == "val")
    truth = dev.iloc[val_rows].set_index("id").pki
    labels = flags[flags.target == target].set_index("id")
    assert labels.index.is_unique and set(labels.index) == set(truth.index)
    np.testing.assert_allclose(labels.loc[truth.index, "pki"], truth, atol=1e-6)
    cliff = labels.loc[truth.index, "cliff"].eq(1).to_numpy()
    scope_suffix = "_with_unlabeled_test" if include_heldout else ""
    folder = work / f"original_gsl_{COMMIT[:8]}_s{seed}{scope_suffix}"
    folder.mkdir(exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"{target} training {len(train_rows)}, validation {len(val_rows)}, device {device}", flush=True)
    config = dict(example_config(source), ExpName=target, TaskNum=1, ClassNum=1, OutputSize=1,
                  MainMetric="RMSE", CUDA_VISIBLE_DEVICES="0", TorchSeed=seed, label_epsilon=0.01,
                  TrialPath=str(folder) + os.sep, ExpDir=str(folder) + os.sep)
    config["DropRate"] = float(config["DropRate"])  # 新版 PyG 的 MLP 将整型 0 错当作序列。
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    with (folder / "upstream.log").open("w", encoding="utf8") as log, redirect_stdout(log):
        opt = Configs(config)
        prepare_adjacency(smiles, opt, device, folder)
        featurizer = PyGGraphFeaturizer(opt)
        # 作者模型的前向只读结构；额外将验证真值屏蔽，单独用 truth 评价。
        graphs = [featurizer.featurize({"SMILES": smi, "Value": y if part == "train" else float("nan")})
                  for smi, y, part in zip(smiles, dev.pki, dev.split)]
        batch = Batch.from_data_list(graphs).to(device)
        idx = torch.as_tensor(train_rows, device=device)
        vidx = torch.as_tensor(val_rows, device=device)
        assert batch.y.isfinite().sum().item() == len(idx) and batch.y[idx].isfinite().all()
        trainer = RelationTrainer.__new__(RelationTrainer)
        trainer.opt, trainer.device, trainer.smiles_list, trainer.log_loss = opt, device, smiles, False
        trainer.net = trainer.BuildModel()
        trainer.BuildOptimizer()
        trainer.BuildCriterion()
        trainer.lr_sch = scheduler(trainer)
        stopper = EarlyStopController(opt)
        best, best_short, best_short_epoch = float("inf"), float("inf"), 0
        short_active = True
        history = []
        for epoch in range(1, opt.args["MaxEpoch"] + 1):
            trainer.net.train()
            trainer.TrainOneEpoch(trainer.net, [batch], idx, vidx, [], trainer.optimizer, trainer.criterion, None)
            trainer.net.eval()
            with torch.inference_mode():
                pred = trainer.net(batch)[0][vidx].flatten().cpu().numpy()
            err = (pred - truth.to_numpy()) ** 2
            rmse, cliff_rmse = float(np.sqrt(err.mean())), float(np.sqrt(err[cliff].mean()))
            if not np.isfinite(rmse):
                raise ValueError(f"{target} nonfinite at epoch {epoch}")
            history.append(dict(target=target, seed=seed, epoch=epoch, val_rmse=rmse))
            if rmse < best:
                best, best_epoch, best_pred = rmse, epoch, pred.copy()
                torch.save(trainer.net.state_dict(), folder / "best.pt")
            if short_active and epoch <= 100:
                if rmse < best_short:
                    best_short, best_short_epoch, short_pred = rmse, epoch, pred.copy()
                short_stop = epoch
                short_active = epoch - best_short_epoch < 15
            if stopper.ShouldStop({"RMSE": rmse}, epoch - 1):
                break
        # 独立再读一次验证最优权重，确认保留的预测对应正确轮次。
        trainer.net.load_state_dict(torch.load(folder / "best.pt", map_location=device, weights_only=True))
        with torch.inference_mode():
            replay = trainer.net(batch)[0][vidx].flatten().cpu().numpy()
        np.testing.assert_allclose(best_pred, replay, atol=1e-5, rtol=1e-5)
    (folder / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf8")
    predictions, results = [], []
    for protocol, value, chosen, stop in [("published_budget", best_pred, best_epoch, epoch),
                                          ("100_patience15", short_pred, best_short_epoch, short_stop)]:
        errors = (value - truth.to_numpy()) ** 2
        results.append(dict(target=target, seed=seed, protocol=protocol, epoch=chosen, stop_epoch=stop,
                            n_train=len(train_rows), n_graph=len(dev), n_val=len(truth), n_cliff=int(cliff.sum()),
                            rmse_all=np.sqrt(errors.mean()), rmse_cliff=np.sqrt(errors[cliff].mean()),
                            n_unlabeled_test=int((dev.split == "unlabeled_structure").sum()),
                            development_sha256=sha256((work / "development.csv").read_bytes()).hexdigest(),
                            upstream_commit=COMMIT, torch=torch.__version__, pyg=torch_geometric.__version__,
                            rdkit=rdBase.rdkitVersion, device=str(device)))
        predictions.append(pd.DataFrame(dict(target=target, seed=seed, protocol=protocol, id=truth.index,
                                             pki=truth.to_numpy(), cliff=cliff.astype(int), prediction=value)))
    print(target, [(r["epoch"], r["rmse_all"], r["rmse_cliff"]) for r in results], flush=True)
    return pd.DataFrame(results), pd.concat(predictions), pd.DataFrame(history)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True, help="作者 GSL-MPP 固定提交的本地 checkout")
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--targets", nargs="+", choices=TARGETS, default=list(TARGETS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[11, 22, 33])
    parser.add_argument("--include-heldout-structures", action="store_true",
                        help="官方测试只提供无标签结构；按相同开发验证集选模与评分")
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    source = args.upstream.resolve()
    assert subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip() == COMMIT
    if subprocess.run(["git", "-C", str(source), "diff", "--quiet", "HEAD", "--", "Models", "TrainingFramework", "example.py"]).returncode:
        raise ValueError("作者实现含未提交改动")
    sys.path.insert(0, str(source))
    flags = pd.read_csv(HERE / "rf_mix_predictions.csv", usecols=["target", "id", "pki", "cliff"])
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(3)
    data = []
    prefix = "original_gsl_with_unlabeled_test" if args.include_heldout_structures else "original_gsl"
    for seed in args.seeds:
        for target in args.targets:
            data.append(run_target(source, target, args.input_root, flags, seed, args.include_heldout_structures))
            for i, name in enumerate(("results", "predictions", "history")):
                pd.concat([item[i] for item in data]).to_csv(args.output / f"{prefix}_{name}.csv", index=False)
