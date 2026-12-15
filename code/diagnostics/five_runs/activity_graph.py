"""五种子归纳评估。训练只使用 T，验证和独立测试查询均从固定的 T 参考库取两跳。"""
import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from main_benchmark import TARGETS, WEIGHTS_HASH, digest
from chem_edges import ChemicalEdges, DOUBLE_CUT_ARMS, EDGE_SIZES, FRAGMENT_ARMS, MMP_ARMS
from encoder import encode_structures
from episodes import two_hop_query
from model import RelationRegressor
from train import make_graph

TASKS = dict(TARGETS, CHEMBL5023_Ki="mtac-mdm2-benchmark")
SEEDS = [11, 22, 33, 44, 55]


def references(train):
    ids = sorted(train.index)
    return sorted(np.random.default_rng(2026).choice(ids, size=min(96,len(ids)), replace=False).tolist())


def chemistry(smiles, folder, arm):
    return ChemicalEdges(smiles, folder, use_mmp=arm in MMP_ARMS,
                         mmp_max_cuts=2 if arm in DOUBLE_CUT_ARMS else 1)


class LocalEvaluation:
    """将多个相互隔离的查询子图打包。共享边的投影只算一次，子图中的权重仍独立归一化。"""
    def __init__(self, graph, device):
        self.graph = graph.to(device)
        assert graph.node_features[graph.query_rows, -2:].count_nonzero() == 0
        src, dst = graph.edge_index
        assert ((src < graph.query_rows[0]) | (src == dst)).all()
        numbered = replace(graph, edge_attr=torch.arange(len(src)))
        index = {ident: i for i,ident in enumerate(graph.node_ids)}
        self.parts = []
        locals_ = [two_hop_query(numbered, i) for i in graph.query_rows.tolist()]
        for lower in range(0,len(locals_),12):
            group = locals_[lower:lower+12]
            nodes, edges, weights, id_edges, query_rows = [], [], [], [], []
            offset = 0
            for g in group:
                nodes.extend(index[ident] for ident in g.node_ids)
                edges.append(g.edge_index + offset)
                weights.append(g.init_edge_weight)
                id_edges.append(g.edge_attr)
                query_rows.append(offset + g.query_rows.item())
                offset += len(g.node_ids)
            self.parts.append(tuple(v.to(device) for v in (torch.tensor(nodes),torch.cat(edges,1),
                              torch.cat(weights),torch.cat(id_edges),torch.tensor(query_rows))))

    @torch.inference_mode()
    def values(self, model):
        model.eval()
        h = model.node_projection(self.graph.node_features)
        gates1 = model.gcn1.edge_gate(self.graph.edge_attr)
        gates2 = model.gcn2.edge_gate(self.graph.edge_attr)
        result = []
        for nodes, edges, base, idx, query in self.parts:
            h0, g1, g2 = h[nodes], gates1[idx], gates2[idx]
            a = model.initial_graph_mix
            first = a*base + (1-a)*model.first_graph(h0, edges)
            h1 = model._encode(h0, edges, first, g1, g2)
            second = a*base + (1-a)*model.second_graph(h1, edges)
            w = (1-model.graph_update_ratio)*first + model.graph_update_ratio*second
            h2 = model._encode(h0, edges, w, g1, g2)
            result.append(model.predict(h0[query] + model.output_projection(h2[query])).flatten())
        return torch.cat(result).cpu().numpy()


def fresh(seed, arm, device):
    torch.manual_seed(seed)
    return RelationRegressor(300, use_mmp=arm in FRAGMENT_ARMS).to(device)


def fit(train, val, emb, chem, arm, seed, fixed, folder, signature, device):
    mean, std = train.pki.mean(), train.pki.std(ddof=0) or 1.0
    z = ((train.pki - mean)/std).to_dict()
    val_graph = make_graph(fixed, val.index.tolist(), z, emb, chem, arm, "cpu")
    evaluation = LocalEvaluation(val_graph, device)
    model = fresh(seed, arm, device)
    # 对照原始两跳前向，核实批量评估的图裁剪、归一化和门控实现。
    model.eval()
    with torch.inference_mode():
        actual = evaluation.values(model)[:2]
        expected = [model(local)[local.query_rows].item() for i in val_graph.query_rows.tolist()[:2]
                    for local in [two_hop_query(val_graph,i).to(device)]]
        np.testing.assert_allclose(actual,expected,atol=2e-5,rtol=1e-5)
    optimizer = torch.optim.Adam(model.parameters(),lr=.001)
    rng, ref_rng = np.random.default_rng(seed), np.random.default_rng(12026)
    ids = train.index.to_numpy()
    best, best_epoch = float("inf"), 0
    history = []
    for epoch in range(1, 101):
        hidden = set(rng.choice(ids,size=max(1, round(.2*len(ids))),replace=False))
        queries = [i for i in ids if i in hidden]
        pool = [i for i in ids if i not in hidden]
        refs = sorted(ref_rng.choice(pool,size=min(96,len(pool)),replace=False))
        episode = make_graph(refs, queries, z, emb, chem, arm, device)
        model.train()
        pred = model(episode)[episode.query_rows]
        loss = torch.nn.functional.mse_loss(pred,pred.new_tensor([z[i] for i in queries]))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        estimates = evaluation.values(model)*std + mean
        rmse = float(np.sqrt(np.mean((estimates-val.pki.to_numpy())**2)))
        if not np.isfinite(rmse):
            raise ValueError(f"Non-finite validation error at epoch {epoch}")
        history.append({"epoch":epoch,"train_mse_z":loss.item(),"val_rmse":rmse})
        if rmse < best:
            best, best_epoch = rmse, epoch
            best_predictions = estimates.copy()
            checkpoint = dict(model=model.state_dict(), mean=float(mean), std=float(std), epoch=epoch,
                              val_rmse=rmse, signature=signature, seed=int(seed), arm=arm)
            torch.save(checkpoint,folder/"best.tmp")
            (folder/"best.tmp").replace(folder/"best.pt")
        if epoch-best_epoch >= 15:
            break
    pd.DataFrame(history).to_csv(folder/"history.csv",index=False)
    pd.DataFrame({"id":val.index,"prediction":best_predictions}).to_csv(folder/"validation.csv",index=False)


def run(args, work=None):
    work = work if work is not None else args.root / TASKS[args.target]
    dev_file = args.dev or work/"development.csv"
    dev = pd.read_csv(dev_file)
    train = dev[dev.split.eq("train")].set_index("id").sort_index()
    val = dev[dev.split.eq("val")].set_index("id").sort_index()
    assert len(dev)==len(train)+len(val) and dev.id.is_unique and np.isfinite(dev.pki).all()
    fixed = references(train)
    out = args.out/args.label/args.target
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"id":fixed}).to_csv(out/"reference_ids.csv",index=False)
    weights = args.root/"contextpred.pth"
    assert digest(weights) == WEIGHTS_HASH
    structure = pd.read_csv(work/"structures.csv",usecols=["id","smiles"]).set_index("id").smiles
    signature = sha256(("strict-T-r96-twohop-v1:"+digest(dev_file)+":"+WEIGHTS_HASH+":"+
                       ",".join(fixed)).encode()).hexdigest()
    if args.stage in ("fit","all"):
        # 只有这些开发分子的结构会进入任何训练或选模计算。
        smi = structure.loc[dev.id].to_dict()
        emb = encode_structures(smi,weights,work/"cache")
        for arm in args.arms:
            chem = chemistry(smi,work/"cache",arm)
            for seed in args.seeds:
                folder = out/arm/f"s{seed}"
                folder.mkdir(parents=True,exist_ok=True)
                if not (folder/"validation.csv").exists():
                    fit(train,val,emb,chem,arm,seed,fixed,folder,signature,args.device)
                saved = torch.load(folder/"best.pt",map_location="cpu",weights_only=True)
                assert saved["signature"]==signature and saved["seed"]==seed and saved["arm"]==arm
                print(args.target,arm,seed,"best",saved["epoch"],flush=True)
    if args.stage in ("predict","all"):
        test = pd.read_csv(work/"test_queries.csv",usecols=["id","source_row"])
        assert test.source_row.is_unique and set(test.id).isdisjoint(dev.id)
        ids = sorted(test.id.unique())
        smi = structure.loc[[*fixed,*ids]].to_dict()
        emb = encode_structures(smi,weights,work/"cache")
        for arm in args.arms:
            chem = chemistry(smi,work/"cache",arm)
            mean, std = train.pki.mean(), train.pki.std(ddof=0) or 1.0
            z = ((train.pki - mean)/std).to_dict()
            graph = make_graph(fixed,ids,z,emb,chem,arm,"cpu")
            evaluation = LocalEvaluation(graph,args.device)
            for seed in args.seeds:
                folder = out/arm/f"s{seed}"
                saved = torch.load(folder/"best.pt",map_location=args.device,weights_only=True)
                assert saved["signature"]==signature and saved["arm"]==arm and saved["seed"]==seed
                np.testing.assert_allclose([mean,std],[saved["mean"],saved["std"]])
                net = fresh(seed,arm,args.device)
                net.load_state_dict(saved["model"])
                score = evaluation.values(net)*std+mean
                assert np.isfinite(score).all()
                # 复核训练后的权重在单查询原生前向与批次计算一致。
                with torch.inference_mode():
                    local = two_hop_query(graph,graph.query_rows[0].item()).to(args.device)
                    expected = net(local)[local.query_rows].item()*std+mean
                    np.testing.assert_allclose(score[0],expected,atol=3e-5,rtol=1e-6)
                values = pd.Series(score,index=ids)
                frame = test.assign(prediction=test.id.map(values),target=args.target,arm=arm,seed=seed)
                frame.to_csv(folder/"predictions.csv",index=False)
                receipt = dict(target=args.target,arm=arm,seed=seed,train_ids=len(train),val_ids=len(val),
                               test_rows=len(test),known_refs=len(fixed),epoch=saved["epoch"],
                               validation_rmse=saved["val_rmse"],signature=signature,
                               checkpoint_sha256=digest(folder/"best.pt"),queries_sha256=digest(work/"test_queries.csv"),
                               development_sha256=digest(dev_file))
                (folder/"receipt.json").write_text(json.dumps(receipt,indent=2),encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--target",choices=TASKS,required=True)
    parser.add_argument("--dev",type=Path)
    parser.add_argument("--label",default="strict_graph")
    parser.add_argument("--out",type=Path,default=HERE)
    parser.add_argument("--arms",nargs="+",default=["ecfp_mmp","ecfp_delta","scalar"],choices=EDGE_SIZES)
    parser.add_argument("--seeds",nargs="+",type=int,default=SEEDS)
    parser.add_argument("--stage",choices=("fit","predict","all"),default="all")
    parser.add_argument("--device",default="cpu",choices=("cpu","cuda"))
    parser.add_argument("--threads",type=int,default=2)
    args=parser.parse_args()
    torch.set_num_threads(args.threads)
    run(args)
