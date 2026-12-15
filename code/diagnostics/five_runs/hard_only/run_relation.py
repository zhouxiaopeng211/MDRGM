"""在四份仅含困难样本的数据上重新训练关系模型，保存盲预测供单独评分。"""
import argparse
import gc
import subprocess
import sys
from pathlib import Path

import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import activity_graph as graph
import activity_gsl as gsl

TARGETS = {"GR": "CHEMBL2034_Ki", "GSK3b": "CHEMBL262_Ki",
           "H1": "CHEMBL231_Ki", "MDM2": "CHEMBL5023_Ki"}


def write_coverage(work, result_dir):
    """只看参考与查询的结构，记录实际选入的入边及其中可表示为单切替换的边数。"""
    references = pd.read_csv(result_dir / "reference_ids.csv").id.tolist()
    queries = pd.read_csv(work / "test_queries.csv", usecols=["id", "source_row"])
    assert not set(queries.id).intersection(references)
    smiles = pd.read_csv(work / "structures.csv", usecols=["id", "smiles"]).set_index("id").smiles
    pool = smiles.loc[[*references, *sorted(queries.id.unique())]].to_dict()
    chemistry = graph.chemistry(pool, work / "cache", "ecfp_mmp")
    counts = []
    for query in queries.id:
        neighbors = chemistry.neighbors(query, references, k=10)
        matches = sum(chemistry.mmp_status(ref, query) == "matched" for ref, _ in neighbors)
        counts.append((len(neighbors), matches))
    queries[["n_reference_edges", "n_mmp_edges"]] = counts
    queries.to_csv(result_dir / "direct_coverage.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="包含 contextpred.pth 的缓存目录")
    parser.add_argument("--upstream", type=Path, required=True, help="已固定提交的 GSL-MPP 仓库")
    parser.add_argument("--data", type=Path, default=HERE / "data")
    parser.add_argument("--out", type=Path, default=HERE / "pred_rel")
    parser.add_argument("--targets", nargs="+", choices=TARGETS, default=list(TARGETS))
    parser.add_argument("--models", nargs="+", choices=["abc", "gsl"], default=["abc", "gsl"])
    parser.add_argument("--seeds", nargs="+", type=int, default=graph.SEEDS)
    args = parser.parse_args()
    args.upstream = args.upstream.resolve()
    if "gsl" in args.models:
        commit = subprocess.check_output(["git", "-C", str(args.upstream), "rev-parse", "HEAD"], text=True)
        assert commit.strip() == gsl.COMMIT
        subprocess.run(["git", "-C", str(args.upstream), "diff", "--quiet", "HEAD", "--",
                        "Models", "TrainingFramework", "example.py"], check=True)
        sys.path.insert(0, str(args.upstream))

    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    args.device = "cuda" if torch.cuda.is_available() else "cpu"
    args.dev, args.label, args.stage = None, "strict_graph", "all"
    args.arms = ["ecfp_mmp", "ecfp_delta", "scalar"]
    for short in args.targets:
        args.target = TARGETS[short]
        work = args.data / short
        # 两类模型复用主实验拟合、按验证选轮、冻结后逐查询预测的原流程。
        if "abc" in args.models:
            graph.run(args, work=work)
            write_coverage(work, args.out / args.label / args.target)
            gc.collect()
            torch.cuda.empty_cache()
        if "gsl" in args.models:
            gsl.run_target(args, args.target, work=work)
            gc.collect()
            torch.cuda.empty_cache()
