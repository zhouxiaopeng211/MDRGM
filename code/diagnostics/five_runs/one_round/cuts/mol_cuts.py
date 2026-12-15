"""One-round fragment ablation. Original fitting loop. No test scores here."""
from mol_cache import OUT, PARENT, torch, RDLogger, ChemicalEdges, data
from mol_one import original, CachedInputs, OneEvaluation, net, digest, save, two_hop_query
from chem_edges import DELTA_ARMS, DOUBLE_CUT_ARMS
import numpy as np
import json, time, argparse

ARMS=['ecfp_mmp','ecfp_mmp2','mmp_only','mmp2_only']
SEEDS=original.SEEDS

def cut_net(arm,k,seed,device):
    assert arm in ARMS
    # All variants retain the 1539-wide projection. The first 1024 inputs are
    # zero for fragment-only variants, following the original activity study.
    return net('ecfp_mmp', k, seed, device)


class CutInputs(original.Inputs):
    def __init__(self, smiles, folder, task):
        single=CachedInputs(smiles,folder)
        self.emb=single.emb
        self.chem=single.chem
        self.dual=ChemicalEdges(smiles,OUT/'mol'/task/'cache',True,mmp_max_cuts=2)
        assert self.chem._ids==self.dual._ids
        assert all(self.dual._pairs.get(p)==v for p,v in self.chem._pairs.items())
        assert all(v[0].count('*')==2 for p,v in self.dual._pairs.items() if p not in self.chem._pairs)
        self.signature=dict(single=single.signature,single_pairs=len(self.chem._pairs),dual_pairs=len(self.dual._pairs))
        self.audited=set()

    def graph(self,refs,queries,z,arm):
        assert arm in ARMS
        # Build the exact node and topology tensors via the old implementation.
        # Select a 1539-dimensional placeholder; replace each fragment block below.
        g=super().graph(refs,queries,z,'mmp_only')
        feat=g.edge_attr.numpy()
        ids=g.node_ids
        if arm not in DELTA_ARMS:
            feat[:,:1024]=0
        chem=self.dual if arm in DOUBLE_CUT_ARMS else self.chem
        src,dst=g.edge_index.numpy()
        for i,(a,b) in enumerate(zip(src,dst)):
            if a!=b and chem.transformation(ids[a],ids[b]) is not None:
                feat[i,1024:]=chem.features(ids[a],ids[b],arm)[1024:]
        if arm not in self.audited:
            for i,(a,b) in enumerate(zip(src,dst)):
                assert np.array_equal(feat[i],chem.features(ids[a],ids[b],arm))
            assert (src[src!=dst]<len(refs)).all()
            self.audited.add(arm)
        return g


def run(task, device):
    folder,ends,dev,q,refs=data(task)
    manifest=json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
    for file,expected in manifest['split_files_sha256'].items():
        assert digest(folder/file)==expected
    train,val=dev[dev.split.eq('T')],dev[dev.split.eq('V')]
    assert list(q.columns)==['smiles'] and len(refs)==len(set(refs))==96
    out=OUT/'mol'/task
    ck=out/'checkpoints'
    ck.mkdir(exist_ok=True,parents=True)
    reg=(task=='ESOL')
    start=time.monotonic()
    print('Preparing',task,flush=True)
    inputs=CutInputs(dev.smiles.to_dict(),folder,task)
    signature=dict(rounds=1,data=manifest['split_files_sha256'],train=inputs.signature,
                   runner=digest(OUT/'mol_cuts.py'),ablation=digest(PARENT/'mol_one.py'),
                   fit=digest(PARENT.parent/'moleculenet_relation.py'),device=device,torch=str(torch.__version__))
    print('Fitting',task,inputs.signature,flush=True)
    for arm in ARMS:
        for s in SEEDS:
            dest=ck/f'{arm}_{s}.pt'
            if dest.exists():
                prev=torch.load(dest,map_location='cpu',weights_only=True)
                assert prev['signature']==signature and prev['arm']==arm and prev['seed']==s
                continue
            state=original.fit(arm,s,folder,ends,train,val,refs,inputs,device,reg)
            assert not any('second_graph' in key for key in state['state'])
            for layer in ('gcn1','gcn2'):
                assert state['state'][layer+'.mmp_weight'].shape==(64,515)
                if arm not in DELTA_ARMS:
                    assert not state['state'][layer+'.edge_projection.weight'].count_nonzero()
            state.update(arm=arm,seed=s,signature=signature)
            tmp=dest.with_suffix('.tmp')
            torch.save(state,tmp)
            tmp.replace(dest)
            print(task,arm,s,'frozen',state['epoch'],round(time.monotonic()-start,1),flush=True)
    del inputs
    # Test references are fixed before sampling and shared by all four arms.
    inputs=CutInputs({**train.loc[refs].smiles.to_dict(),**q.smiles.to_dict()},folder,task)
    y=train[ends].to_numpy()
    k=len(ends)
    mean=np.nanmean(y,axis=0) if reg else np.zeros(k)
    std=np.nanstd(y,axis=0).clip(min=1e-8) if reg else np.ones(k)
    z=dict(zip(train.index,(y-mean)/std))
    results=[]
    coverage={}
    baseline=None
    for arm in ARMS:
        graph=inputs.graph(refs,q.index,z,arm)
        if baseline is None:
            baseline=graph
        else:
            for key in ('edge_index','node_features','init_edge_weight','query_rows'):
                assert torch.equal(getattr(graph,key),getattr(baseline,key))
        src,dst=graph.edge_index
        n=len(refs)
        hit=(dst>=n)&(graph.edge_attr[:,1024]>0)
        coverage[arm]=dict(queries=int(dst[hit].unique().numel()),edges=int(hit.sum()),n=len(q))
        ev=OneEvaluation(graph,device)
        for s in SEEDS:
            path=ck/f'{arm}_{s}.pt'
            state=torch.load(path,weights_only=True,map_location='cpu')
            model=cut_net(arm,k,s,device)
            model.load_state_dict(state['state'])
            pred=ev.values(model).reshape(-1,k)
            with torch.inference_mode():
                for j in [0,len(q)//2,len(q)-1]:
                    local=two_hop_query(graph,int(graph.query_rows[j])).to(device)
                    direct=model(local)[local.query_rows].cpu().numpy().reshape(k)
                    np.testing.assert_allclose(pred[j],direct,atol=2e-5,rtol=1e-5)
            pred=pred*std+mean if reg else 1/(1+np.exp(-pred.clip(-80,80)))
            save(out,arm,s,q.index,ends,pred,state['epoch'])
            results.append(dict(dataset=task,arm=arm,seed=s,best_epoch=state['epoch'],
                                validation=state['best'] if reg else -state['best'],
                                ckpt=digest(path),pred=digest(out/'predictions'/f'{arm}_{s}.csv')))
    assert coverage['ecfp_mmp']==coverage['mmp_only'] and coverage['ecfp_mmp2']==coverage['mmp2_only']
    report=dict(protocol=signature,test=inputs.signature,coverage=coverage,runs=results)
    (out/'blind.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('Blind predictions finished',task,coverage,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--tasks',nargs='+',default=['Tox21','ESOL','BBBP'])
    parser.add_argument('--device',default='cuda')
    args=parser.parse_args()
    RDLogger.DisableLog('rdApp.*')
    original.ARMS={arm:arm for arm in ARMS}
    original.net=cut_net
    original.LocalEvaluation=OneEvaluation
    for task in args.tasks:
        run(task,args.device)
