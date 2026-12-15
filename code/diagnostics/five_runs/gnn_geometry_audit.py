"""训练结束后核验空间信息缺失在哪个划分，登记评测脚本与预测文件的 SHA256。"""
import argparse
import hashlib
import json
from pathlib import Path
import pandas as pd


HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True, type=Path)
    args = parser.parse_args()
    missing = {json.loads(p.read_text(encoding='utf-8'))['smiles']
               for p in (HERE / 'gnn_geometry_missing').glob('*.json')}
    rows = []
    datasets = {'GR':'gr-validation-neighbors','GSK3beta':'gsk-threshold-confirm',
                'H1':'h1-threshold-confirm','MDM2':'mtac-mdm2-benchmark'}
    for label, task in datasets.items():
        work = args.root / task
        dev = pd.read_csv(work / 'development.csv', usecols=['id','split'])
        test = pd.read_csv(work / 'test_queries.csv', usecols=['id']).assign(split='test')
        struct = pd.read_csv(work / 'structures.csv').set_index('id').smiles
        for split, g in pd.concat([dev,test]).groupby('split'):
            rows.append((label, split, len(g), int(struct.loc[g.id].isin(missing).sum())))
    pd.DataFrame(rows,columns=['dataset','split','n','n_missing_geometry']).to_csv(
        HERE / 'gnn_geometry_audit.csv',index=False)
    # 所有 MoleculeNet SchNet 测试预测提交后，才生成这部分统计。此处仅读结构。
    general=HERE/'moleculenet_data'
    if all((general/task/'predictions'/f'SchNet_{seed}.csv').is_file()
           for task in ('Tox21','BBBP','ESOL') for seed in (11,22,33,44,55)):
        generic=[]
        for task in ('Tox21','BBBP','ESOL'):
            d=pd.read_csv(general/task/'development.csv', usecols=['id','smiles','split'])
            q=pd.read_csv(general/task/'queries.csv', usecols=['id','smiles']).assign(split='test')
            for split,g in pd.concat([d,q]).groupby('split'):
                generic.append((task,split,len(g),int(g.smiles.isin(missing).sum())))
        pd.DataFrame(generic,columns=['dataset','split','n','n_missing_geometry']).to_csv(
            HERE/'moleculenet_geometry_audit.csv',index=False)
    # 原程序成功完成的种子全部获得真实的距离图；使用扩展程序后才可能触发回退。
    names = ['gnn_models.py','gnn_geometry_guard.py','gnn_activity.py']
    pred = sorted((HERE/'gnn_predictions').glob('*/*/seed_*.csv'))
    assert len(pred) == 4*3*5
    receipt = {'scripts_sha256':{n:sha(HERE/n) for n in names},
               'predictions_sha256':{p.relative_to(HERE).as_posix():sha(p) for p in pred}}
    frozen = HERE/'gnn_activity_receipt.json'
    if frozen.exists():
        # Preserve the actual revision recorded at freezing. Later geometry audits may also
        # cover MoleculeNet, whose disconnected salts require an additional edge filter.
        prior=json.loads(frozen.read_text(encoding='utf8'))
        assert receipt['predictions_sha256']==prior['predictions_sha256']
    else:
        frozen.write_text(json.dumps(receipt,indent=2), encoding='utf-8')
