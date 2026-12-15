"""训练/预测主流程。查询真值只用于计算损失或验证误差，不会传给建图函数。"""
from time import monotonic

import numpy as np
import pandas as pd
import torch

from episodes import make_episode, two_hop_query
from chem_edges import FRAGMENT_ARMS
from model import RelationRegressor


DEFAULT_NEIGHBORS = 10
DEFAULT_PATIENCE = 15


def make_graph(ref_ids, query_ids, labels_z, embeddings, chemistry, arm, device,
               neighbors: int = DEFAULT_NEIGHBORS, min_similarity: float | None = None):
    """在这里截断标签可见范围。图构造器根本拿不到查询节点的活性。"""
    if isinstance(neighbors, bool) or not isinstance(neighbors, int) or neighbors < 1:
        raise ValueError("邻居预算必须是正整数")
    visible = {mol_id: labels_z[mol_id] for mol_id in ref_ids}
    return make_episode(ref_ids, query_ids, visible, embeddings, chemistry, arm,
                        k=neighbors, min_similarity=min_similarity).to(device)


@torch.inference_mode()
def validation_rmse(model, folds, mean, std):
    """每个验证分子只作为查询计分一次。不同折先汇总平方误差再开根号。"""
    model.eval()
    errors = []
    for graph, truth in folds:
        predicted = model(graph)[graph.query_rows].cpu().numpy() * std + mean
        errors.extend((predicted - truth) ** 2)
    return float(np.sqrt(np.mean(errors)))


def train_one(development, embeddings, chemistry, arm, seed, epochs, device, folder, signature,
              neighbors: int = DEFAULT_NEIGHBORS, patience: int = DEFAULT_PATIENCE,
              train_refs: int | None = None, min_similarity: float | None = None, node_fp_dim: int = 0,
              query_penalty=None):
    """一个靶点、一个种子、一种边表示。保存验证最优的回归器及其活性标准化参数。"""
    if patience < 0:
        raise ValueError("早停等待轮数必须大于或等于零")
    if train_refs is not None and train_refs < 1:
        raise ValueError("训练参考库上限必须是正整数")
    folder.mkdir(parents=True, exist_ok=True)
    train = development.query("split == 'train'").set_index("id").sort_index()
    val = development.query("split == 'val'").set_index("id").sort_index()
    if len(train) < 2 or set(val.fold) != set(range(5)):
        raise ValueError("至少需要两个训练身份和五个非空的验证遮盖组")
    mean = float(train.pki.mean())
    std = float(train.pki.std(ddof=0)) or 1.0
    train_z = ((train.pki - mean) / std).to_dict()
    val_z = ((val.pki - mean) / std).to_dict()
    # 三组重置相同的初始权重。掩码使用独立随机数生成器，不受模型运算顺序影响。
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    # 参考抽样单独固定种子。切换训练参考数时，仍能重放相同的查询遮盖序列。
    reference_rng = np.random.default_rng(12026)
    dimension = len(next(iter(embeddings.values())))
    model = RelationRegressor(dimension, use_mmp=arm in FRAGMENT_ARMS,
                              node_fp_dim=node_fp_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    # 五份验证图的参考与查询始终固定，可以只建一次。
    folds = []
    for fold in range(5):
        refs = val.index[val.fold != fold].tolist()
        queries = val.index[val.fold == fold].tolist()
        graph = make_graph(refs, queries, val_z, embeddings, chemistry, arm, device, neighbors, min_similarity)
        folds.append((graph, val.loc[queries, "pki"].to_numpy()))

    ids = train.index.tolist()
    n_mask = min(len(ids) - 1, max(1, round(0.2 * len(ids))))
    best_rmse, best_epoch = float("inf"), 0
    history = []
    start = monotonic()
    for epoch in range(1, epochs + 1):
        hidden = set(rng.choice(ids, size=n_mask, replace=False))
        queries = [i for i in ids if i in hidden]
        refs = [i for i in ids if i not in hidden]
        if train_refs is not None and len(refs) > train_refs:
            sampled_refs = set(reference_rng.choice(refs, size=train_refs, replace=False))
            refs = [i for i in refs if i in sampled_refs]
        graph = make_graph(refs, queries, train_z, embeddings, chemistry, arm, device, neighbors, min_similarity)
        model.train()
        prediction = model(graph)[graph.query_rows]
        target = prediction.new_tensor([train_z[i] for i in queries])
        query_mse = torch.nn.functional.mse_loss(prediction, target)
        # 诊断可用同一批遮盖查询另加监督。额外监督不进入建图、节点输入或验证选模。
        loss = query_mse if query_penalty is None else query_mse + query_penalty(queries, prediction, target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        rmse = validation_rmse(model, folds, mean, std)
        if not np.isfinite(rmse):
            raise ValueError("验证误差不是有限值，请检查标签与梯度")
        history.append((epoch, query_mse.item(), rmse, len(queries), monotonic() - start))
        if rmse < best_rmse:
            best_rmse, best_epoch = rmse, epoch
            best = dict(model=model.state_dict(), embedding_dim=dimension, mean=mean, std=std,
                        arm=arm, seed=seed, epoch=epoch, validation_rmse=rmse, signature=signature,
                        neighbors=neighbors if min_similarity is None else None, min_similarity=min_similarity,
                        patience=patience, train_refs=train_refs)
            # 写完再替换，意外中断不会留下半个权重文件。
            tmp = folder / "best.tmp"
            torch.save(best, tmp)
            tmp.replace(folder / "best.pt")
        # patience=0 用于对照实验。每轮仍选最优验证权重，同时跟踪训练至指定上限。
        if patience > 0 and epoch - best_epoch >= patience:
            break
    pd.DataFrame(history, columns=["epoch", "train_mse_z", "val_rmse_pki", "n_masked",
                                   "seconds"]).to_csv(folder / "history.csv", index=False)
    rule = f"k={neighbors}" if min_similarity is None else f"Tanimoto>={min_similarity:g}"
    print(f"{arm} seed={seed} {rule}  最优轮次 {best_epoch}  验证 RMSE={best_rmse:.4f}", flush=True)


@torch.inference_mode()
def predict_one(val, queries, embeddings, chemistry, checkpoint, device, signature,
                neighbors: int = DEFAULT_NEIGHBORS, min_similarity: float | None = None, expected_arm=None):
    """冻结后从已测验证参考库选边，主方案对每个查询独立取两跳子图，最后还原官方行序。"""
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    if saved["arm"] == "mmp":
        raise ValueError("旧 C 组只含 MMP。请先训练同时使用 ECFP 指纹差的 ecfp_mmp 组。")
    if expected_arm is not None and saved["arm"] != expected_arm:
        raise ValueError(f"权重属于 {saved['arm']} 组，预测请求为 {expected_arm}")
    if saved["signature"] != signature:
        raise ValueError("数据划分或 GIN 权重已更换，请使用对应的模型")
    # 旧权重只有默认的 top-10 配置，没有单独存预算。
    saved_neighbors = saved.get("neighbors", DEFAULT_NEIGHBORS)
    if saved.get("min_similarity") != min_similarity or (min_similarity is None and saved_neighbors != neighbors):
        raise ValueError("权重的选边规则与预测请求不同，请使用相同的邻居数或相似度门槛")
    model = RelationRegressor(saved["embedding_dim"], use_mmp=saved["arm"] in FRAGMENT_ARMS).to(device)
    model.load_state_dict(saved["model"])
    model.eval()
    mean, std = saved["mean"], saved["std"]
    use_two_hops = neighbors == DEFAULT_NEIGHBORS and min_similarity is None
    ref_pki = val.set_index("id").pki
    if use_two_hops:
        ref_pki = ref_pki.sort_index()
    ref_z = ((ref_pki - mean) / std).to_dict()
    query_ids = list(queries.id.unique())
    by_id = {}
    # 主方案分批复用参考边，待测分子互不连边，只在 CPU 上保留候选图。
    # 其他邻居数、固定门槛的历史对照，仍将所有参考与一个待测分子送入模型。
    chunk = 64 if use_two_hops else 1
    for start in range(0, len(query_ids), chunk):
        batch_ids = query_ids[start:start + chunk]
        graph = make_graph(list(ref_z), batch_ids, ref_z, embeddings, chemistry, saved["arm"], "cpu",
                           neighbors, min_similarity)
        for mol_id, row in zip(batch_ids, graph.query_rows.tolist()):
            local = (two_hop_query(graph, row) if use_two_hops else graph).to(device)
            by_id[mol_id] = model(local)[local.query_rows].item() * std + mean
    result = queries[["source_row", "id"]].copy()
    result["y_pred"] = result.id.map(by_id)
    result["arm"], result["seed"] = saved["arm"], saved["seed"]
    result["neighbors"] = neighbors if min_similarity is None else None
    result["min_similarity"] = min_similarity
    result["inference_scope"] = "two_hop" if use_two_hops else "all_refs"
    return result
