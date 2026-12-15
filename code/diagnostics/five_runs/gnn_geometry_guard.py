"""仅当 ETKDG 两次均失败时，保留原子并屏蔽空间边，把缺失情况写入可核验记录。"""
import json
from pathlib import Path
import runpy
import sys
from uuid import uuid4

import numpy as np
from rdkit import Chem
import gnn_models


HERE = Path(__file__).resolve().parent
original_distances = gnn_models.distances


def distances_or_missing(smiles, cache):
    # 只读取结构计算的记录，不使用活性、训练划分或测试信息。
    key = gnn_models.conformer_path(smiles, cache).stem
    marker = HERE / 'gnn_geometry_missing' / (key + '.json')
    if not marker.exists():
        try:
            distances = original_distances(smiles, cache)
            if '.' not in smiles:
                return distances
            # ETKDG places disconnected components independently, so their relative distances
            # are undefined. Keep every atom and every within-component spatial interaction.
            mol = Chem.MolFromSmiles(smiles)
            component = np.empty(mol.GetNumAtoms(),dtype=np.int64)
            for i,atoms in enumerate(Chem.GetMolFrags(mol)):
                component[list(atoms)] = i
            source,dest = distances[:2].astype(np.int64)
            return distances[:,component[source]==component[dest]]
        except ValueError as exc:
            if not str(exc).startswith('三维构象生成失败'):
                raise
            marker.parent.mkdir(parents=True, exist_ok=True)
            tmp = marker.with_suffix('.' + uuid4().hex + '.tmp')
            tmp.write_text(json.dumps({'smiles': smiles, 'conformer_key': key,
                                       'reason': 'ETKDGv3 and random-coordinate retry both failed'},
                                      ensure_ascii=False), encoding='utf-8')
            tmp.replace(marker)
    # 空的半径邻接表禁用距离消息，SchNet 的原子读出仍能给该分子预测。
    return np.empty((3, 0), dtype=np.float32)


if __name__ == '__main__':
    entry = sys.argv.pop(1)
    if entry not in ('gnn_activity.py', 'moleculenet_gnn.py'):
        raise ValueError(entry)
    gnn_models.distances = distances_or_missing
    runpy.run_path(str(HERE / entry), run_name='__main__')
