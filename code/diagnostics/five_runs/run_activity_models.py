"""一台机器上串行跑四个活性基准，避免并发加载多个 PyTorch 进程耗尽内存。"""
import argparse
import gc
import subprocess
import sys
from pathlib import Path

import torch

import activity_graph as ag
import activity_gsl as gsl


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--targets", nargs="+", choices=ag.TASKS, default=list(ag.TASKS))
    parser.add_argument("--models", nargs="+", choices=["abc","gsl"], default=["abc","gsl"])
    parser.add_argument("--seeds", nargs="+", type=int, default=ag.SEEDS)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    args.upstream = args.upstream.resolve()
    assert subprocess.check_output(["git","-C",str(args.upstream),"rev-parse","HEAD"],text=True).strip()==gsl.COMMIT
    subprocess.run(["git","-C",str(args.upstream),"diff","--quiet","HEAD","--","Models","TrainingFramework","example.py"],check=True)
    sys.path.insert(0,str(args.upstream))
    args.device = "cuda" if torch.cuda.is_available() else "cpu"
    args.stage, args.dev, args.arms = "all", None, ["ecfp_mmp","ecfp_delta","scalar"]
    args.out, args.label = ag.HERE, "strict_graph_"+args.device
    for t in args.targets:
        args.target = t
        if "abc" in args.models:
            ag.run(args)
            gc.collect()
            torch.cuda.empty_cache()
        if "gsl" in args.models:
            gsl.run_target(args,t)
            gc.collect()
            torch.cuda.empty_cache()
