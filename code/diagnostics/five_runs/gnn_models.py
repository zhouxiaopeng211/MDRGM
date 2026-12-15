"""从头训练单分子 GIN、SchNet 和 D-MPNN，提供统一的盲测接口。"""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from rdkit import Chem, rdBase
from rdkit.Chem import AllChem
from torch import nn
from torch.nn import functional as F


# 结构缓存与活性标签、划分、训练随机数相互独立。每个分子采用固定的构象生成种子。
def conformer_path(smiles, cache):
    key = sha256((rdBase.rdkitVersion + ':ETKDGv3-v1:' + smiles).encode()).hexdigest()
    return Path(cache) / (key + '.npy')


def distances(smiles, cache):
    path = conformer_path(smiles, cache)
    if path.is_file():
        return np.load(path, allow_pickle=False)
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    params = AllChem.ETKDGv3()
    params.randomSeed = 2026
    params.maxIterations = 40
    params.numThreads = 1
    if AllChem.EmbedMolecule(mol, params) < 0:
        params.useRandomCoords = True
        params.maxIterations = 150
        if AllChem.EmbedMolecule(mol, params) < 0:
            raise ValueError(f'三维构象生成失败：{smiles}')
    # 隐式氢用来生成几何；网络使用与其他模型相同的原始分子原子集合。
    count = Chem.MolFromSmiles(smiles).GetNumAtoms()
    xyz = mol.GetConformer().GetPositions()[:count]
    dist = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=2)
    src, dst = np.where((dist < 5.) & ~np.eye(count, dtype=bool))
    result = np.stack([src, dst, dist[src, dst]]).astype('float32')
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + '-' + uuid4().hex + '.npy')
    np.save(tmp, result, allow_pickle=False)
    tmp.replace(path)
    return result


@lru_cache(maxsize=24000)
def molecular_graph(smiles, geometry, cache):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError(f'无效 SMILES：{smiles}')
    # 分栏的类别编码分别表示元素、度、形式电荷、氢数、芳香性、手性和杂化。
    atoms = [[min(a.GetAtomicNum(), 118), min(a.GetDegree(), 10), np.clip(a.GetFormalCharge()+5, 0, 10),
              min(a.GetTotalNumHs(), 8), int(a.GetIsAromatic()), min(int(a.GetChiralTag()), 7),
              min(int(a.GetHybridization()), 8)] for a in mol.GetAtoms()]
    if geometry:
        spatial = distances(smiles, cache)
        src, dst = spatial[:2].astype('int64')
        attr = spatial[2].copy()
    else:
        src, dst, attr = [], [], []
        types = [Chem.BondType.SINGLE, Chem.BondType.DOUBLE, Chem.BondType.TRIPLE, Chem.BondType.AROMATIC]
        for b in mol.GetBonds():
            i, j, t = b.GetBeginAtomIdx(), b.GetEndAtomIdx(), b.GetBondType()
            row = [types.index(t)+1 if t in types else 0, int(b.GetIsConjugated()),
                   int(b.IsInRing()), min(int(b.GetStereo()), 7)]
            src.extend((i, j))
            dst.extend((j, i))
            attr.extend((row, row))
        attr = np.asarray(attr, dtype='int64').reshape(-1, 4)
    return np.array(atoms, dtype='int64'), np.asarray(src,'int64'), np.asarray(dst,'int64'), attr


def batches(ids, structures, targets, geometry, cache, device, shuffle_seed=None):
    ids = list(ids)
    if shuffle_seed is not None:
        np.random.default_rng(shuffle_seed).shuffle(ids)
    with ThreadPoolExecutor(max_workers=5 if geometry else 1) as ex:
        graphs = list(ex.map(lambda i: molecular_graph(structures[i], geometry, str(cache)), ids))
    out = []
    for start in range(0, len(ids), 64):
        chunk = graphs[start:start+64]
        atoms, src, dst, attr = zip(*chunk)
        sizes = np.array([len(a) for a in atoms])
        offsets = np.cumsum(sizes)-sizes
        arrays = [np.concatenate(atoms), np.concatenate([s+i for s,i in zip(src,offsets)]),
                  np.concatenate([s+i for s,i in zip(dst,offsets)]), np.concatenate(attr),
                  np.repeat(np.arange(len(chunk)), sizes), sizes]
        graph = tuple(torch.from_numpy(x).to(device) for x in arrays)
        labels = None if targets is None else torch.as_tensor(
            np.asarray([targets[i] for i in ids[start:start+64]]).reshape(len(chunk), -1),
            dtype=torch.float32, device=device)
        out.append((graph, labels))
    return out


def aggregate(x, index, size):
    return x.new_zeros(size, x.shape[-1]).index_add_(0, index, x)


class Categorical(nn.Module):
    def __init__(self, sizes, h):
        super().__init__()
        self.register_buffer('offsets', torch.tensor(np.cumsum([0, *sizes[:-1]])))
        self.emb = nn.Embedding(sum(sizes), h)

    def forward(self, x):
        return self.emb(x + self.offsets).sum(1)


class GIN(nn.Module):
    """分子 GIN，以原子自身及带键类型的邻居求和后过 MLP，分子取原子均值。"""
    def __init__(self, outputs, h=64):
        super().__init__()
        self.atom = Categorical([119,11,11,9,2,8,9], h)
        self.bond = nn.ModuleList([Categorical([5,2,2,8],h) for _ in range(3)])
        self.mlps = nn.ModuleList([nn.Sequential(nn.Linear(h,h*2),nn.ReLU(),nn.Linear(h*2,h),
                                                  nn.LayerNorm(h),nn.ReLU()) for _ in range(3)])
        self.head = nn.Sequential(nn.Linear(h,h),nn.ReLU(),nn.Linear(h,outputs))

    def forward(self, atom, src, dst, bond, mol, sizes):
        x = self.atom(atom)
        for mlp, emb in zip(self.mlps, self.bond):
            x = mlp(x + aggregate(x[src] + emb(bond),dst,len(x)))
        return self.head(aggregate(x,mol,len(sizes))/sizes[:,None])


class DMPNN(nn.Module):
    """沿定向化学键传消息，减去反向键以禁止立即折返，末层聚合到原子。"""
    def __init__(self, outputs, h=64):
        super().__init__()
        self.atom = Categorical([119,11,11,9,2,8,9], h)
        self.bond = Categorical([5,2,2,8],h)
        self.initial = nn.Linear(2*h,h,bias=False)
        self.update = nn.Linear(h,h,bias=False)
        self.atom_out = nn.Linear(2*h,h)
        self.head = nn.Sequential(nn.Linear(h,h),nn.ReLU(),nn.Linear(h,outputs))

    def forward(self, atom, src, dst, bond, mol, sizes):
        x = self.atom(atom)
        initial = F.relu(self.initial(torch.cat([x[src], self.bond(bond)],1)))
        hidden = initial
        reverse = torch.arange(len(src),device=src.device) ^ 1
        for _ in range(2):
            incoming = aggregate(hidden,dst,len(x))[src] - hidden[reverse]
            hidden = F.relu(initial + self.update(incoming))
        x = F.relu(self.atom_out(torch.cat([x,aggregate(hidden,dst,len(x))],1)))
        return self.head(aggregate(x,mol,len(sizes))/sizes[:,None])


class ShiftedSoftplus(nn.Module):
    def forward(self,x):
        return F.softplus(x) - 0.69314718056


class SchNet(nn.Module):
    """高斯展开原子间距离；连续滤波卷积，以三个加性相互作用模块更新原子表示。"""
    def __init__(self, outputs, h=64):
        super().__init__()
        self.atom = nn.Embedding(119,h)
        self.register_buffer('centers', torch.linspace(0,5,32))
        self.filters = nn.ModuleList([nn.Sequential(nn.Linear(32,h),ShiftedSoftplus(),nn.Linear(h,h))
                                      for _ in range(3)])
        self.projects = nn.ModuleList([nn.Linear(h,h,bias=False) for _ in range(3)])
        self.updates = nn.ModuleList([nn.Sequential(nn.Linear(h,h),ShiftedSoftplus(),nn.Linear(h,h))
                                      for _ in range(3)])
        self.head = nn.Sequential(nn.Linear(h,h//2),ShiftedSoftplus(),nn.Linear(h//2,outputs))

    def forward(self, atom, src, dst, distance, mol, sizes):
        x = self.atom(atom[:,0])
        rbf = torch.exp(-0.5*((distance[:,None]-self.centers[None,:])/(5/31))**2)
        cutoff = 0.5*(torch.cos(torch.pi*distance/5)+1)
        for filt, proj, upd in zip(self.filters,self.projects,self.updates):
            messages = proj(x)[src]*filt(rbf)*cutoff[:,None]
            x = x + upd(aggregate(messages,dst,len(x)))
        return aggregate(self.head(x),mol,len(sizes))/sizes[:,None]


@torch.no_grad()
def evaluate(net, graphs):
    net.eval()
    return torch.cat([net(*g) for g,_ in graphs]).cpu().numpy()


def predict_gnn(method, structures, fit_ids, val_ids, test_ids, targets, seed, task, graph_cache,
                device='cpu', max_epochs=100, patience=15):
    """测试分子仅在最佳权重冻结后读取。targets 只含 T/V；分类按端点屏蔽缺测值。"""
    fit_ids, val_ids, test_ids = map(list,(fit_ids,val_ids,test_ids))
    assert set(targets)==set(fit_ids)|set(val_ids)
    assert not (set(fit_ids)&set(val_ids) or set(targets)&set(test_ids))
    assert len(test_ids)==len(set(test_ids)) and task in ('classification','regression')
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    transform = {i:np.asarray(y,dtype='float32').reshape(-1) for i,y in targets.items()}
    ytrain=np.stack([transform[i] for i in fit_ids])
    yval=np.stack([transform[i] for i in val_ids])
    if task=='regression':
        mean,std=np.nanmean(ytrain,axis=0),np.nanstd(ytrain,axis=0).clip(min=1e-8)
        transform={i:(y-mean)/std for i,y in transform.items()}
    geometry=method=='SchNet'
    train=batches(fit_ids,structures,transform,geometry,graph_cache,device,seed)
    valid=batches(val_ids,structures,transform,geometry,graph_cache,device)
    network={'SchNet':SchNet,'D-MPNN':DMPNN,'GIN':GIN}[method](ytrain.shape[1]).to(device)
    opt=torch.optim.Adam(network.parameters(),lr=0.001)
    best, best_epoch, weights = np.inf, 0, None
    endpoints=[j for j in range(yval.shape[1]) if len(np.unique(yval[np.isfinite(yval[:,j]),j]))==2]
    if task=='classification' and not endpoints:
        raise ValueError("验证集无同时含正负样本的端点")
    for epoch in range(1,max_epochs+1):
        network.train()
        for i in rng.permutation(len(train)):
            graph,y=train[i]
            pred=network(*graph)
            keep=torch.isfinite(y)
            y=y.nan_to_num()
            loss=(F.binary_cross_entropy_with_logits(pred,y,reduction='none') if task=='classification'
                  else (pred-y).square())
            opt.zero_grad(set_to_none=True)
            (loss.masked_fill(~keep,0.).sum()/keep.sum().clamp_min(1)).backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(),5.)
            opt.step()
        val=evaluate(network,valid)
        if task=='regression':
            metric=float(np.sqrt(np.nanmean((val*std+mean-yval)**2)))
        else:
            metric=-np.mean([roc_auc_score(yval[np.isfinite(yval[:,j]),j],
                                           val[np.isfinite(yval[:,j]),j]) for j in endpoints])
        if metric<best:
            best, best_epoch, weights=metric,epoch,deepcopy(network.state_dict())
        if epoch-best_epoch>=patience:
            break
    if weights is None:
        raise ValueError("验证分数异常，无法选择权重")
    network.load_state_dict(weights)
    test=batches(test_ids,structures,None,geometry,graph_cache,device)
    output=evaluate(network,test)
    output=output*std+mean if task=='regression' else 1/(1+np.exp(-output.clip(-80,80)))
    assert output.shape==(len(test_ids),ytrain.shape[1]) and np.isfinite(output).all()
    return output,best_epoch
