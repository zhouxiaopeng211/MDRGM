"""命令行入口。按 prepare → train → predict → score 运行，或用 inspect 单看一条分子边。"""
import argparse
import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import pandas as pd
import torch

from chem_edges import ChemicalEdges, EDGE_SIZES, MMP_ARMS, MCS_ARMS, DOUBLE_CUT_ARMS
from data import download_official_csv, prepare_data
from encoder import encode_structures
from score import ARMS, MCS_ARM, DEFAULT_NEIGHBORS, score
from train import DEFAULT_PATIENCE, predict_one, train_one


WEIGHTS_URL = "https://raw.githubusercontent.com/snap-stanford/pretrain-gnns/master/chem/model_gin/contextpred.pth"
WEIGHTS_HASH = "9538cef4c19ea734be8490a8eda8e17f9cb5df76a77ef069c6a8d5f5b8195564"


def weight_file(custom, work):
    """默认使用官方 ContextPred 权重，核对 SHA-256 后才缓存。也可指定本地权重。"""
    if custom is not None:
        return custom
    path = work / "contextpred.pth"
    if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == WEIGHTS_HASH:
        return path
    with urlopen(WEIGHTS_URL, timeout=60) as response:
        contents = response.read()
    if hashlib.sha256(contents).hexdigest() != WEIGHTS_HASH:
        raise ValueError("下载的 GIN 权重与已核对的官方权重不一致")
    with NamedTemporaryFile(dir=work, delete=False) as f:
        f.write(contents)
    Path(f.name).replace(path)
    return path


def inspect_edge(args):
    """两分子小例子可独立运行。直接看原始位差和替换片段，不需要训练或 GIN 权重。"""
    show_mmp = args.arm in MMP_ARMS or args.arm in ("all", "all-mcs")
    chem = ChemicalEdges({"j": args.source, "i": args.query}, args.work / "cache", use_mmp=show_mmp,
                         mmp_max_cuts=2 if args.arm in DOUBLE_CUT_ARMS else 1)
    ranked = chem.neighbors("i", ["j"], 1)
    similarity = ranked[0][1] if ranked else 0.0
    edge = bool(ranked) and (args.min_similarity is None or similarity >= args.min_similarity)
    delta = chem.features("j", "i", "ecfp_delta")
    print("j → i", args.source, "→", args.query)
    print("A  Tanimoto =", similarity, "  候选边存在 =", edge)
    print("B  新增指纹位", (delta > 0).nonzero()[0].tolist())
    print("   消失指纹位", (delta < 0).nonzero()[0].tolist())
    if show_mmp:
        pair = chem.transformation("j", "i")
        mode = args.arm if args.arm in MMP_ARMS else "ecfp_mmp"
        hybrid = chem.features("j", "i", mode)
        mmp_flag = hybrid[EDGE_SIZES["ecfp_delta"]]
        print(mode, "整分子差值通道的非零位数", (hybrid[:EDGE_SIZES["ecfp_delta"]] != 0).sum(),
              "边向量维数", hybrid.size,
              "  matched =", int(mmp_flag), "  MMP 状态", chem.mmp_status("j", "i"))
        if pair:
            print("   原片段", pair[0], "  新片段", pair[1], "  共有结构", pair[2])
        print("这条候选边有可用 MMP 消息 =", bool(edge and pair))
    if args.arm in MCS_ARMS or args.arm == "all-mcs":
        print("MCS70 匹配状态", chem.mcs_status("j", "i"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["inspect", "prepare", "train", "predict", "score", "plot"])
    parser.add_argument("--work", type=Path, default=Path("runs/CHEMBL2034_Ki"),
                        help="单个靶点的输入、缓存和结果目录")
    parser.add_argument("--target", default="CHEMBL2034_Ki", help="prepare 使用的靶点名称")
    parser.add_argument("--csv", type=Path, help="可选的 MoleculeACE 格式本地文件")
    parser.add_argument("--weights", type=Path, help="预训练 GIN 的 contextpred.pth")
    parser.add_argument("--arm", choices=["all", "all-mcs", *EDGE_SIZES, "mmp"], default="all",
                        help="默认 all 包含 A/B/C；all-mcs 同时比较 A/B/C/D")
    parser.add_argument("--split-seed", type=int, default=2026)
    parser.add_argument("--seed", type=int, default=11, help="训练权重与训练遮盖序列的种子")
    rule = parser.add_mutually_exclusive_group()
    rule.add_argument("--neighbors", type=int, default=DEFAULT_NEIGHBORS,
                      help="每个分子最多接收的参考近邻数，不含自环（默认 10）")
    rule.add_argument("--min-similarity", "--threshold", type=float,
                      help="改为接收所有 Tanimoto 达到该门槛的参考，无数量上限")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--node-ecfp", action="store_true", help="在每个节点的 GIN 特征后附加整分子 ECFP")
    parser.add_argument("--patience", type=int, default=DEFAULT_PATIENCE,
                        help="验证误差未刷新时等待几轮；0 表示跑满 epochs。预测、评分、绘图使用同一参数定位结果")
    parser.add_argument("--train-refs", type=int,
                        help="每个训练轮次最多可见的参考分子数。默认取全部未遮盖分子，后续阶段传同值定位结果")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--source", default="Cc1ccc(O)cc1", help="inspect 的参考分子 SMILES")
    parser.add_argument("--query", default="Oc1ccc(Cl)cc1", help="inspect 的查询分子 SMILES")
    args = parser.parse_args()
    if args.arm == "mmp":
        args.arm = "ecfp_mmp"
    if args.neighbors < 1:
        parser.error("--neighbors 至少为 1")
    if args.min_similarity is not None and not 0 < args.min_similarity <= 1:
        parser.error("--min-similarity 须大于 0 且不超过 1")
    if args.patience < 0:
        parser.error("--patience 至少为 0")
    if args.train_refs is not None and args.train_refs < 1:
        parser.error("--train-refs 至少为 1")
    work = args.work
    work.mkdir(parents=True, exist_ok=True)
    # 默认预算继续读写原路径。结构、分片、编码缓存不依赖这个预算，可以共用。
    seed_dir = f"seed_{args.seed}"
    if args.min_similarity is not None:
        seed_dir += f"_t{args.min_similarity}"
    elif args.neighbors != DEFAULT_NEIGHBORS:
        seed_dir += f"_k{args.neighbors}"
    if args.patience != DEFAULT_PATIENCE:
        seed_dir += f"_p{args.patience}"
    if args.train_refs is not None:
        seed_dir += f"_r{args.train_refs}"
    if args.node_ecfp:
        seed_dir += "_nodefp"
    folder = work / seed_dir
    if args.stage == "inspect":
        return inspect_edge(args)
    if args.stage == "prepare":
        path = args.csv or download_official_csv(args.target, work / "input.csv")
        prepare_data(path, args.target, work, args.split_seed)
        print("数据清单与划分已保存", work / "data_manifest.json")
        return
    arms = {"all": ARMS, "all-mcs": (*ARMS, MCS_ARM)}.get(args.arm, (args.arm,))
    # 将扩展组和单独组的评分放在各自目录；重复评分不会覆盖常规 A/B/C 对照表。
    report_dir = folder if args.arm == "all" else folder / f"score_{args.arm}"
    if args.stage == "plot":
        from figures import plot_results
        return plot_results(report_dir, work, expected_arms=arms)
    if args.epochs < 1:
        parser.error("--epochs 至少为 1")
    if not (work / "development.csv").is_file():
        parser.error("请先用 prepare 生成该靶点的划分")
    torch.set_num_threads(min(4, os.cpu_count() or 1))

    # 建图只拿当前阶段可以看到的身份。测试真值文件只有 score.py 读取。
    dev = pd.read_csv(work / "development.csv", dtype={"id": str})
    val = dev.loc[dev.split == "val"]
    all_smiles = pd.read_csv(work / "structures.csv", dtype={"id": str}).set_index("id").smiles
    if args.stage == "train":
        ids = dev.id.tolist()
    else:
        queries = pd.read_csv(work / "test_queries.csv", dtype={"id": str})
        ids = list(dict.fromkeys([*val.id, *queries.id]))
    smiles = all_smiles.loc[ids].to_dict()
    cache = work / "cache"
    chem = ChemicalEdges(smiles, cache, use_mmp=bool(MMP_ARMS.intersection(arms)),
                         mmp_max_cuts=2 if DOUBLE_CUT_ARMS.intersection(arms) else 1)

    # 训练权重只绑定开发划分与 GIN。测试名单另外编号，新增查询不必重新训练。
    development_key = hashlib.sha256((work / "development.csv").read_bytes()).hexdigest()
    if args.stage != "train":
        digest = hashlib.sha256(development_key.encode())
        digest.update((work / "test_queries.csv").read_bytes())
        data_key = digest.hexdigest()
    if args.stage == "score":
        return score(work, folder, chem, val, queries, data_key, args.seed, neighbors=args.neighbors,
                     min_similarity=args.min_similarity, arms=arms, report_dir=report_dir)

    checkpoint = weight_file(args.weights, work)
    signature = development_key + ":" + hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    embeddings = encode_structures(smiles, checkpoint, cache)
    if args.node_ecfp:
        signature += ":node-ecfp"
        embeddings = chem.add_node_fingerprints(embeddings)
    for arm in arms:
        arm_dir = folder / arm
        if args.stage == "train":
            train_one(dev, embeddings, chem, arm, args.seed, args.epochs, args.device, arm_dir,
                      signature, neighbors=args.neighbors, patience=args.patience, train_refs=args.train_refs,
                      min_similarity=args.min_similarity,
                      node_fp_dim=EDGE_SIZES["ecfp_delta"] if args.node_ecfp else 0)
        else:
            best = arm_dir / "best.pt"
            result = predict_one(val, queries, embeddings, chem, best, args.device, signature,
                                 neighbors=args.neighbors, min_similarity=args.min_similarity, expected_arm=arm)
            result["checkpoint_sha256"] = hashlib.sha256(best.read_bytes()).hexdigest()
            result["data_key"] = data_key
            tmp = arm_dir / "predictions.tmp"
            result.to_csv(tmp, index=False)
            tmp.replace(arm_dir / "predictions.csv")
            print(f"{arm} 已预测 {len(result)} 条测试记录")


if __name__ == "__main__":
    main()
