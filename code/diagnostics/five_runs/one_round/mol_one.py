"""One-round A/B/C ablation with the original MoleculeNet fitting and sampling loop.

Run from any directory with molml Python and -B. No truth file is opened here.
"""
from pathlib import Path
from types import MethodType
import argparse
import hashlib
import json
import sys
import time

import numpy as np
from rdkit import Chem, RDLogger, rdBase
import torch

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent
sys.path.insert(0, str(BASE))
import moleculenet_relation as original
from moleculenet_common import data, save
from activity_graph import LocalEvaluation, WEIGHTS_HASH
from chem_edges import ChemicalEdges, _digest
from encoder import _CACHE_VERSION, _read_cache
from episodes import two_hop_query

SEEDS = original.SEEDS
ARMS = original.ARMS
NET = original.net


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def forward(self, graph):
    """Keep the two original layers with the first edge weights, then use the original head."""
    x = self.dropout(self.node_projection(graph.node_features))
    a = self.initial_graph_mix
    w = a * graph.init_edge_weight + (1 - a) * self.first_graph(x, graph.edge_index)
    h = self._encode(x, graph.edge_index, w, self.gcn1.edge_gate(graph.edge_attr),
                     self.gcn2.edge_gate(graph.edge_attr))
    return self.predict(x + self.dropout(self.output_projection(h))).squeeze(-1)


def net(arm, k, seed, device):
    # Construct the exact original first, to preserve all common random initial weights.
    model = NET(arm, k, seed, device)
    del model.second_graph
    model.forward = MethodType(forward, model)
    return model


class OneEvaluation(LocalEvaluation):
    """Original isolated two-hop subgraphs. Combine disjoint batches to avoid small GPU calls."""
    def __init__(self, graph, device):
        super().__init__(graph, device)
        self.query_order = graph.query_rows.tolist()
        parts = []
        offset = 0
        for nodes, edges, base, ids, query in self.parts:
            parts.append((nodes, edges + offset, base, ids, query + offset))
            offset += len(nodes)
        self.parts = [torch.cat(items, dim=axis) for items, axis in zip(zip(*parts), [0,1,0,0,0])]

    @torch.inference_mode()
    def values(self, model):
        model.eval()
        nodes, edges, base, ids, query = self.parts
        x = model.node_projection(self.graph.node_features)[nodes]
        a = model.initial_graph_mix
        w = a * base + (1-a) * model.first_graph(x, edges)
        h = model._encode(x, edges, w, model.gcn1.edge_gate(self.graph.edge_attr)[ids],
                         model.gcn2.edge_gate(self.graph.edge_attr)[ids])
        return model.predict(x[query] + model.output_projection(h[query])).flatten().cpu().numpy()


class CachedInputs(original.Inputs):
    """Restore the exact frozen GIN and single-cut mmpdb tables, read-only."""
    def __init__(self, smiles, folder):
        cache = folder / 'cache'
        items = sorted(smiles.items())
        key = (_CACHE_VERSION, WEIGHTS_HASH, rdBase.rdkitVersion, items)
        key = hashlib.sha256(json.dumps(key, ensure_ascii=False).encode()).hexdigest()
        ids = [i for i, _ in items]
        embeddings = _read_cache(cache / f'contextpred-{key}.npz', ids)
        if embeddings is None:
            raise ValueError((folder, 'missing GIN cache', key))
        self.emb = dict(zip(ids, embeddings))
        self.chem = ChemicalEdges(smiles, cache, False)
        structure_key = _digest([(i,Chem.MolToSmiles(Chem.MolFromSmiles(s), isomericSmiles=True))
                                 for i,s in items])
        for path in sorted(cache.glob('mmp-*.json'), key=lambda p:p.stat().st_size):
            with path.open('r', encoding='utf-8') as stream:
                if structure_key not in stream.read(512):
                    continue
            record = json.loads(path.read_text(encoding='utf-8'))
            meta = record['metadata']
            assert meta['structures_sha256'] == structure_key and meta['rdkit'] == rdBase.rdkitVersion
            assert meta['fragment_args'] == ['--num-cuts','1','--num-jobs','1']
            assert _digest(record['data']) == record['data_sha256']
            self.chem._mmp_enabled = True
            self.chem._restore_mmp(record['data'])
            self.signature = [key, record['data_sha256']]
            return
        raise ValueError((folder, 'missing MMP cache'))


def run(task, device):
    folder, ends, dev, q, anchors = data(task)
    manifest = json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
    for name, expected in manifest['split_files_sha256'].items():
        assert digest(folder / name) == expected, (task, name)
    train, val = dev[dev.split.eq('T')], dev[dev.split.eq('V')]
    assert len(anchors)==len(set(anchors))==96 and list(q.columns)==['smiles']
    assert set(train.scaffold).isdisjoint(val.scaffold) if 'scaffold' in train else True
    out = ROOT / 'mol' / task
    ck = out / 'checkpoints'
    ck.mkdir(exist_ok=True, parents=True)
    reg = task=='ESOL'
    start = time.perf_counter()
    print(task, 'preparing train input', device, flush=True)
    train_inputs = CachedInputs(dev.smiles.to_dict(), folder)
    signature = {'rounds':1, 'data':manifest['split_files_sha256'], 'train_cache':train_inputs.signature,
                 'fit_sha256': digest(BASE/'moleculenet_relation.py'), 'model_sha256':digest(BASE.parents[1]/'model.py'),
                 'ablation_sha256':digest(Path(__file__)), 'device':device, 'torch':str(torch.__version__)}
    for method in ARMS:
        for seed in SEEDS:
            dest = ck / f'{method}_{seed}.pt'
            if dest.exists():
                prev = torch.load(dest,map_location='cpu',weights_only=True)
                assert prev['signature']==signature and prev['seed']==seed and prev['method']==method
                continue
            state = original.fit(method,seed,folder,ends,train,val,anchors,train_inputs,device,reg)
            assert not any('second_graph' in k for k in state['state'])
            state.update(method=method,seed=seed,signature=signature)
            tmp = dest.with_suffix('.tmp')
            torch.save(state, tmp)
            tmp.replace(dest)
            print(task,method,seed,'frozen',state['epoch'],'elapsed',round(time.perf_counter()-start,2),flush=True)
    del train_inputs
    # Test graph construction begins after every run of this dataset has been frozen.
    test_inputs = CachedInputs({**train.loc[anchors].smiles.to_dict(), **q.smiles.to_dict()},folder)
    yy = train[ends].to_numpy()
    k = len(ends)
    mean = np.nanmean(yy,axis=0) if reg else np.zeros(k)
    std = np.nanstd(yy,axis=0).clip(min=1e-8) if reg else np.ones(k)
    z = dict(zip(train.index,(yy-mean)/std))
    receipts = []
    for m,arm in ARMS.items():
        graph = test_inputs.graph(anchors,q.index,z,arm)
        ev = OneEvaluation(graph,device)
        for s in SEEDS:
            path = ck/f'{m}_{s}.pt'
            state = torch.load(path,map_location='cpu',weights_only=True)
            model = net(arm,k,s,device)
            model.load_state_dict(state['state'])
            pred = ev.values(model).reshape(-1,k)
            with torch.inference_mode():
                for j in [0,len(q)//2,len(q)-1]:
                    local = two_hop_query(graph,int(graph.query_rows[j])).to(device)
                    expect = model(local)[local.query_rows].cpu().numpy().reshape(k)
                    np.testing.assert_allclose(pred[j],expect,atol=2e-5,rtol=1e-5)
            pred = pred*std+mean if reg else 1/(1+np.exp(-pred.clip(-80,80)))
            save(out,m,s,q.index,ends,pred,state['epoch'])
            receipts.append(dict(dataset=task,model=m,seed=s,epoch=state['epoch'],
                                 validation=state['best'] if reg else -state['best'],
                                 ckpt=digest(path),pred=digest(out/'predictions'/f'{m}_{s}.csv')))
    payload = dict(protocol=signature,test_cache=test_inputs.signature,runs=receipts)
    (out/'blind.json').write_text(json.dumps(payload,indent=2),encoding='utf-8')
    print(task,'blind predictions done',round(time.perf_counter()-start,2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--tasks',nargs='+',default=['ESOL','BBBP','Tox21'])
    p.add_argument('--device',default='cuda')
    args=p.parse_args()
    RDLogger.DisableLog('rdApp.*')
    torch.set_num_threads(2)
    original.net = net
    original.LocalEvaluation = OneEvaluation
    for task in args.tasks:
        run(task,args.device)
