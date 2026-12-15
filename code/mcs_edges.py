"""只在已有候选边上找公共结构，并描述两端未对齐的重原子和键。"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import sqlite3

import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import rdFingerprintGenerator, rdFMCS


MCS_FEATURE_SIZE = 515
_FP = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=256, includeChirality=False)


def _edit_centers(mol, core, mapping):
    """返回差异区域和与该区域相接的共有原子。后者也投射到另一端，保留连接位置。"""
    shared = set(mapping)
    changed = {a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1 and a.GetIdx() not in shared}
    core_bonds = {tuple(sorted((mapping[b.GetBeginAtomIdx()], mapping[b.GetEndAtomIdx()])))
                  for b in core.GetBonds()}
    for bond in mol.GetBonds():
        if min(bond.GetBeginAtom().GetAtomicNum(), bond.GetEndAtom().GetAtomicNum()) <= 1:
            continue
        ends = (bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())
        if tuple(sorted(ends)) not in core_bonds:
            changed.update(ends)
    boundary = {i for i, a in enumerate(mapping) if a in changed}
    return changed, boundary


def _align(a, b, counts_a, counts_b):
    """两端各 ≥70% 重原子，严格键级、价态、完整环，单对限时 1 秒。"""
    na, nb = a.GetNumHeavyAtoms(), b.GetNumHeavyAtoms()
    # 匹配的元素与价态必须相同，此交集给出公共重原子数的安全上限。
    if 10 * sum((counts_a & counts_b).values()) < 7 * max(na, nb):
        return "unmatched", 0.0, 0.0, b"", b""
    result = rdFMCS.FindMCS((a, b), timeout=1, matchValences=True, ringMatchesRingOnly=True,
                             completeRingsOnly=True, matchChiralTag=False,
                             atomCompare=rdFMCS.AtomCompare.CompareElements,
                             bondCompare=rdFMCS.BondCompare.CompareOrderExact)
    if result.canceled:
        return "timeout", 0.0, 0.0, b"", b""
    if not result.numAtoms or 10 * result.numAtoms < 7 * max(na, nb):
        return "unmatched", 0.0, 0.0, b"", b""
    core = Chem.MolFromSmarts(result.smartsString)
    maps = [mol.GetSubstructMatch(core) for mol in (a, b)]
    if not all(maps):
        return "error", 0.0, 0.0, b"", b""
    heavy = sum(a.GetAtomWithIdx(i).GetAtomicNum() > 1 for i in maps[0])
    if not heavy or 10 * heavy < 7 * max(na, nb):
        return "unmatched", 0.0, 0.0, b"", b""
    edits = [_edit_centers(mol, core, m) for mol, m in zip((a, b), maps)]
    if not any(changed for changed, _ in edits):
        return "unmatched", 0.0, 0.0, b"", b""
    attachments = edits[0][1] | edits[1][1]
    bits = []
    for mol, mapping, (changed, _) in zip((a, b), maps, edits):
        centers = sorted(changed.union(mapping[i] for i in attachments))
        fp = _FP.GetFingerprintAsNumPy(mol, fromAtoms=centers) if centers else np.zeros(256, np.uint8)
        bits.append(np.packbits(fp).tobytes())
    return "matched", heavy / na, heavy / nb, *bits


class MCSCache:
    """每个无序结构对计算一次，反向交换两端。缓存不含标签、划分和训练参数。"""
    def __init__(self, smiles_by_id, cache_dir):
        self.smiles = {i: Chem.CanonSmiles(s) for i, s in smiles_by_id.items()}
        self.mols = {s: Chem.MolFromSmiles(s) for s in set(self.smiles.values())}
        self.counts = {s: Counter((a.GetAtomicNum(), a.GetTotalValence()) for a in mol.GetAtoms()
                                  if a.GetAtomicNum() > 1) for s, mol in self.mols.items()}
        cache_dir.mkdir(parents=True, exist_ok=True)
        self.path = cache_dir / f"mcs70-r2-v1-{rdBase.rdkitVersion}.sqlite"
        with closing(sqlite3.connect(self.path, timeout=60)) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS pairs "
                       "(a TEXT,b TEXT,status TEXT,fa REAL,fb REAL,xa BLOB,xb BLOB,PRIMARY KEY(a,b))")
            self.records = {(a,b): (status,fa,fb,xa,xb) for a,b,status,fa,fb,xa,xb
                            in db.execute("SELECT * FROM pairs")}

    def _compute(self, key):
        a, b = key
        try:
            record = _align(self.mols[a], self.mols[b], self.counts[a], self.counts[b])
        except (RuntimeError, ValueError, OverflowError):
            # 单独记录 RDKit 对该结构对的搜索/编码失败，模型仍可使用整分子指纹差。
            record = ("error", 0.0, 0.0, b"", b"")
        return (a, b, *record)

    def prepare(self, pairs, workers=8):
        keys = {tuple(sorted((self.smiles[a], self.smiles[b]))) for a,b in pairs if a != b}
        missing = sorted(keys.difference(self.records))
        if not missing:
            return
        # RDKit 在原生线程上搜索。分块提交让已计算的结果在长任务中也能复用。
        with ThreadPoolExecutor(max_workers=workers) as pool, closing(sqlite3.connect(self.path, timeout=60)) as db:
            for start in range(0, len(missing), 128):
                keys_batch = missing[start:start+128]
                rows = list(pool.map(self._compute, keys_batch))
                with db:
                    db.executemany("INSERT OR IGNORE INTO pairs VALUES (?,?,?,?,?,?,?)", rows)
                # 即使两个作业恰好同时计算一个对，也使用最先保存的同一答案。
                for pair in keys_batch:
                    self.records[pair] = db.execute("SELECT status,fa,fb,xa,xb FROM pairs "
                                                    "WHERE a=? AND b=?", pair).fetchone()

    def record(self, src, dst):
        key = tuple(sorted((self.smiles[src], self.smiles[dst])))
        if src == dst:
            return "unmatched", 0.0, 0.0, b"", b""
        if key not in self.records:
            self.prepare([(src, dst)], workers=1)
        status, fa, fb, xa, xb = self.records[key]
        if self.smiles[src] == key[0]:
            return status, fa, fb, xa, xb
        return status, fb, fa, xb, xa

    def fill(self, out, src, dst):
        status, fa, fb, xa, xb = self.record(src, dst)
        if status == "matched":
            out[:3] = 1, fa, fb
            out[3:259] = np.unpackbits(np.frombuffer(xa, dtype=np.uint8))
            out[259:] = np.unpackbits(np.frombuffer(xb, dtype=np.uint8))
