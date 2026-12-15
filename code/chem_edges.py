"""从单靶点结构表构造候选近邻和有方向的边特征。"""

from __future__ import annotations

import csv
import hashlib
import json
import sqlite3
import subprocess
import sys
from collections.abc import Iterable
from contextlib import closing
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors
from mcs_edges import MCSCache, MCS_FEATURE_SIZE


_FP_SIZE = 1024
_FRAGMENT_SIZE = 256
MMP_FEATURE_SIZE = 3 + 2 * _FRAGMENT_SIZE
DOUBLE_CUT_ARMS = frozenset(("mmp2_only", "ecfp_mmp2"))
MMP_ARMS = frozenset(("mmp_only", "ecfp_mmp")) | DOUBLE_CUT_ARMS
MCS_ARMS = frozenset(("mcs70_only", "ecfp_mcs70"))
FRAGMENT_ARMS = MMP_ARMS | MCS_ARMS
DELTA_ARMS = frozenset(("ecfp_delta", "ecfp_mmp", "ecfp_mmp2", "ecfp_mcs70"))
EDGE_SIZES = {"scalar": _FP_SIZE, "ecfp_delta": _FP_SIZE,
              **dict.fromkeys(MMP_ARMS, _FP_SIZE + MMP_FEATURE_SIZE),
              **dict.fromkeys(MCS_ARMS, _FP_SIZE + MCS_FEATURE_SIZE)}
# 切割 SMARTS、脱盐及分子大小筛选沿用固定版本的 mmpdb 默认值。
_INDEX_ARGS = ("--out", "csv", "--max-variable-heavies", "10")
_CACHE_SCHEMA = 1

# mmpdb 将结构筛选与运行错误一并写入 error_record。
_FILTER_REASONS = {
    "contains '*' atoms",
    "not enough heavy atoms",
    "no non-salts",
    "too many heavy atoms",
    "too many rotatable bonds",
    "multiple fragments",
}


def _digest(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _run_mmpdb(*args: str) -> None:
    result = subprocess.run(
        [sys.executable, "-B", "-m", "mmpdblib", "--quiet", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if result.returncode:
        detail = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(f"mmpdb {args[0]} 失败（{result.returncode}）: {detail}")


class ChemicalEdges:
    """共享相似度候选图。匹配只用结构，是否选边由调用方的参考集合决定。"""

    def __init__(self, smiles_by_id: dict[str, str], cache_dir: Path, use_mmp: bool, mmp_max_cuts: int = 1):
        if mmp_max_cuts not in (1, 2):
            raise ValueError("MMP 最多切割的键数只能是 1 或 2")
        self.mmp_max_cuts = mmp_max_cuts
        rows = sorted(smiles_by_id.items())
        self._ids = [ident for ident, _ in rows]
        self._positions = {ident: index for index, ident in enumerate(self._ids)}
        self._mmp_enabled = use_mmp
        self._alignment = None
        self._smiles_by_id = dict(rows)
        self._cache_dir = Path(cache_dir)
        self._neighbor_order: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._pairs: dict[tuple[str, str], tuple[str, str, str]] = {}
        self._pair_errors: set[tuple[str, str]] = set()
        self._molecule_errors: dict[str, str] = {}
        self._fragment_bits: dict[str, tuple[bool, np.ndarray]] = {}

        generator = rdFingerprintGenerator.GetMorganGenerator(
            radius=2, fpSize=_FP_SIZE, includeChirality=False
        )
        self._fragment_generator = rdFingerprintGenerator.GetMorganGenerator(
            radius=2, fpSize=_FRAGMENT_SIZE, includeChirality=False
        )
        self._bits = np.empty((len(rows), _FP_SIZE), dtype=np.int8)
        self._fingerprints = []
        canonical_smiles = []
        for index, (ident, smiles) in enumerate(rows):
            mol = Chem.MolFromSmiles(smiles)
            if mol is None or not mol.GetNumAtoms():
                raise ValueError(f"分子 {ident!r} 的 SMILES 无效")
            fp = generator.GetFingerprint(mol)
            DataStructs.ConvertToNumpyArray(fp, self._bits[index])
            self._fingerprints.append(fp)
            if use_mmp:
                canonical_smiles.append(Chem.MolToSmiles(mol, isomericSmiles=True))

        if use_mmp and rows:
            self._load_mmp(Path(cache_dir), canonical_smiles)

    def add_node_fingerprints(self, embeddings):
        """把建图时已经算好的整分子指纹接到 GIN 特征后面，不改变边和近邻名单。"""
        return {i: np.concatenate((vector, self._bits[self._positions[i]]))
                for i, vector in embeddings.items()}

    def neighbors(
        self, target: str, reference_ids: Iterable[str], k: int = 10,
        min_similarity: float | None = None,
    ) -> list[tuple[str, float]]:
        """在合法参考库内取前 k 个，或取全部达到指定 Tanimoto 门槛的分子。"""
        if min_similarity is not None and not 0 < min_similarity <= 1:
            raise ValueError("Tanimoto 门槛须大于 0 且不超过 1")
        target_index = self._positions[target]
        allowed = {self._positions[ident] for ident in reference_ids}
        allowed.discard(target_index)
        if (min_similarity is None and k <= 0) or not allowed:
            return []

        if target not in self._neighbor_order:
            scores = np.asarray(
                DataStructs.BulkTanimotoSimilarity(
                    self._fingerprints[target_index], self._fingerprints
                ),
                dtype=np.float64,
            )
            # 指纹已按 ID 排序，稳定排序同时解决相似度并列。
            order = np.argsort(-scores, kind="stable")
            self._neighbor_order[target] = scores, order
        scores, order = self._neighbor_order[target]

        neighbors = []
        for index in order:
            if scores[index] <= 0 or (min_similarity is not None and scores[index] < min_similarity):
                break
            if index in allowed:
                neighbors.append((self._ids[index], float(scores[index])))
                if min_similarity is None and len(neighbors) == k:
                    break
        return neighbors

    def features(self, src: str, dst: str, mode: str) -> np.ndarray:
        """按实验组填写两段边特征：整分子指纹差和可选的局部结构描述。"""
        src_index = self._positions[src]
        dst_index = self._positions[dst]
        if mode not in EDGE_SIZES:
            raise ValueError(f"未知的边特征模式: {mode!r}")
        features = np.zeros(EDGE_SIZES[mode], dtype=np.float32)
        if src == dst or mode == "scalar":
            return features

        # only 组的前 1024 格恒为零：与混合组沿用同一初值和网络结构，单独检验片段。
        if mode in DELTA_ARMS:
            features[:_FP_SIZE] = self._bits[dst_index] - self._bits[src_index]
        if mode == "ecfp_delta":
            return features
        if mode in MCS_ARMS:
            self._mcs_cache().fill(features[_FP_SIZE:], src, dst)
            return features

        if self.mmp_max_cuts != (2 if mode in DOUBLE_CUT_ARMS else 1):
            raise ValueError(f"{mode} 与 MMP 缓存的切割规则不一致")
        transform = self.transformation(src, dst)
        if transform is not None:
            before, after, _ = transform
            from_h, before_bits = self._fragment_bits[before]
            to_h, after_bits = self._fragment_bits[after]
            # 匹配成功才填写后 515 格。没有匹配时，混合组仍有整分子差，only 组只保留相似度边权。
            mmp = features[_FP_SIZE:]
            mmp[:3] = 1, from_h, to_h
            mmp[3 : 3 + _FRAGMENT_SIZE] = before_bits
            mmp[3 + _FRAGMENT_SIZE :] = after_bits
        return features

    def _mcs_cache(self):
        if self._alignment is None:
            self._alignment = MCSCache(self._smiles_by_id, self._cache_dir)
        return self._alignment

    def prepare_mcs(self, pairs, workers=8):
        """提前并行计算即将用到的参考/查询边，只读取两端结构。"""
        self._mcs_cache().prepare(pairs, workers)

    def mcs_status(self, src, dst):
        return self._mcs_cache().record(src, dst)[0]

    def transformation(self, src: str, dst: str) -> tuple[str, str, str] | None:
        """返回已成功编码的原片段、新片段和共有片段，按 src → dst 排列。"""
        pair = self._mmp_key(src, dst)
        if pair is None or pair not in self._pairs:
            return None
        before, after, constant = self._pairs[pair]
        if src == pair[0]:
            return before, after, constant
        return after, before, constant

    def mmp_status(self, src: str, dst: str) -> str:
        """匹配且可编码、没有匹配或工具与解析错误。"""
        pair = self._mmp_key(src, dst)
        if pair is None:
            return "unmatched"
        if pair in self._pairs:
            return "matched"
        if src in self._molecule_errors or dst in self._molecule_errors or pair in self._pair_errors:
            return "error"
        return "unmatched"

    def _mmp_key(self, src: str, dst: str) -> tuple[str, str] | None:
        for ident in (src, dst):
            if ident not in self._positions:
                raise KeyError(ident)
        if src == dst:
            return None
        if not self._mmp_enabled:
            raise ValueError("使用 MMP 边前须以 use_mmp=True 初始化 ChemicalEdges")
        return (src, dst) if src < dst else (dst, src)

    def _load_mmp(self, cache_dir: Path, smiles: list[str]) -> None:
        try:
            mmp_version = version("mmpdb")
        except PackageNotFoundError as exc:
            raise RuntimeError("MMP 需要在同一 Python 环境中安装 mmpdb 3.x") from exc
        if not mmp_version:
            raise RuntimeError("无法读取 mmpdb 版本，检查当前环境中的安装和文件权限")
        if mmp_version.split(".", 1)[0] != "3":
            raise RuntimeError(f"需要 mmpdb 3.x，当前版本为 {mmp_version}")

        # 单切继续使用原缓存；双切缓存额外绑定切割次数和连接点编码约定。
        fragment_args = ("--num-cuts", str(self.mmp_max_cuts), "--num-jobs", "1")
        metadata = {
            "schema": _CACHE_SCHEMA,
            "structures_sha256": _digest(list(zip(self._ids, smiles))),
            "rdkit": rdBase.rdkitVersion,
            "mmpdb": mmp_version,
            "fragment_args": list(fragment_args),
            "index_args": list(_INDEX_ARGS),
            "fragment_fingerprint": {"radius": 2, "bits": _FRAGMENT_SIZE, "chirality": False},
        }
        if self.mmp_max_cuts == 2:
            metadata["two_cut_encoding"] = "single-first-mapped-anchors-v1"
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_dir / f"mmp-{_digest(metadata)}.json"
        if cache_path.is_file():
            try:
                receipt = json.loads(cache_path.read_text(encoding="utf-8"))
                payload = receipt["data"]
                if receipt["metadata"] == metadata and receipt["data_sha256"] == _digest(payload):
                    self._restore_mmp(payload)
                    return
            except (KeyError, TypeError, ValueError):
                pass

        # 同一结构池的并行任务各自使用临时目录，完成后才发布缓存。
        with TemporaryDirectory(dir=cache_dir, prefix="mmpdb-") as directory:
            work = Path(directory)
            payload = self._build_mmp(work, smiles, fragment_args)
            staged = work / "mmp.json"
            receipt = {"metadata": metadata, "data_sha256": _digest(payload), "data": payload}
            staged.write_text(json.dumps(receipt, ensure_ascii=False), encoding="utf-8")
            staged.replace(cache_path)
        self._restore_mmp(payload)

    def _build_mmp(self, work: Path, smiles: list[str], fragment_args: tuple[str, ...]) -> dict:
        source = work / "molecules.smi"
        fragdb = work / "molecules.fragdb"
        pairs = work / "pairs.tsv"
        wire_ids = {str(i): ident for i, ident in enumerate(self._ids)}
        with source.open("w", encoding="utf-8", newline="\n") as stream:
            for i, structure in enumerate(smiles):
                stream.write(f"{structure}\t{i}\n")
        _run_mmpdb("fragment", *fragment_args, str(source), "-o", str(fragdb))
        _run_mmpdb("index", *_INDEX_ARGS, str(fragdb), "-o", str(pairs))

        with closing(sqlite3.connect(fragdb)) as connection:
            fragmented = {row[0] for row in connection.execute("SELECT title FROM record")}
            rejected = dict(connection.execute("SELECT title, errmsg FROM error_record"))
            connection.row_factory = sqlite3.Row
            options = dict(connection.execute("SELECT * FROM options").fetchone())
        filtered = {}
        errors = {}
        for wire_id, ident in wire_ids.items():
            if wire_id not in fragmented:
                reason = rejected.get(wire_id, "mmpdb 未输出分片记录")
                report = filtered if reason in _FILTER_REASONS else errors
                report[ident] = reason

        selected: dict[tuple[str, str], tuple[int, int, str, str, str]] = {}
        bad_pairs: set[tuple[str, str]] = set()
        normalized: dict[str, tuple[str, Chem.Mol] | None] = {}
        with pairs.open(encoding="utf-8", newline="") as stream:
            table = csv.reader(stream, delimiter="\t", quoting=csv.QUOTE_NONE)
            for line, fields in enumerate(table, 1):
                if len(fields) != 6:
                    raise ValueError(f"mmpdb 导出第 {line} 行不是六列 TSV")
                src, dst = wire_ids[fields[2]], wire_ids[fields[3]]
                if src == dst:
                    continue
                pair = (src, dst) if src < dst else (dst, src)
                parts = fields[4].split(">>")
                if len(parts) != 2:
                    bad_pairs.add(pair)
                    continue
                if src != pair[0]:
                    parts.reverse()
                raw_fragments = [*parts, fields[5]]
                for raw in raw_fragments:
                    if raw not in normalized:
                        normalized[raw] = self._parse_fragment(raw)
                before, after, constant = (normalized[raw] for raw in raw_fragments)
                if before is None or after is None or constant is None:
                    bad_pairs.add(pair)
                    continue
                # mmpdb 给两端及共有部分的同一连接点分配相同编号。拒绝数量不一致的记录。
                cuts = before[0].count("*")
                if cuts != after[0].count("*") or cuts != constant[0].count("*"):
                    bad_pairs.add(pair)
                    continue
                try:
                    self._encode_fragment(*before)
                    self._encode_fragment(*after)
                except (RuntimeError, ValueError):
                    bad_pairs.add(pair)
                    continue
                # 先保留原单切匹配；只有没有单切时才补双切。相同切数沿用原并列规则。
                rank = (cuts, -constant[1].GetNumHeavyAtoms(), before[0], after[0], constant[0])
                if pair not in selected or rank < selected[pair]:
                    selected[pair] = rank
        return {
            "pairs": [[*pair, *selected[pair][2:]] for pair in sorted(selected)],
            "error_pairs": [list(pair) for pair in sorted(bad_pairs.difference(selected))],
            "error_molecules": errors,
            "filtered_molecules": filtered,
            "fragment_options": options,
        }

    def _restore_mmp(self, payload: dict) -> None:
        pairs = {}
        for src, dst, before, after, constant in payload["pairs"]:
            for smiles in (before, after):
                if smiles not in self._fragment_bits:
                    fragment = self._parse_fragment(smiles)
                    if fragment is None:
                        raise ValueError(f"缓存中的 MMP 片段无效: {smiles!r}")
                    self._encode_fragment(*fragment)
            pairs[src, dst] = before, after, constant
        self._pairs = pairs
        self._pair_errors = {tuple(pair) for pair in payload["error_pairs"]}
        self._molecule_errors = payload["error_molecules"]

    def _parse_fragment(self, smiles: str) -> tuple[str, Chem.Mol] | None:
        params = Chem.SmilesParserParams()
        params.removeHs = False
        mol = Chem.MolFromSmiles(smiles, params)
        if mol is None:
            return None
        attachments = [atom for atom in mol.GetAtoms() if atom.GetAtomicNum() == 0]
        if not 1 <= len(attachments) <= self.mmp_max_cuts or any(a.GetDegree() != 1 for a in attachments):
            return None
        if len(attachments) == 1:
            attachments[0].SetAtomMapNum(1)
        elif {a.GetAtomMapNum() for a in attachments} != {1, 2}:
            return None
        return Chem.MolToSmiles(mol, isomericSmiles=True), mol

    def _encode_fragment(self, smiles: str, mol: Chem.Mol) -> None:
        if smiles not in self._fragment_bits:
            is_hydrogen = mol.GetNumAtoms() == 2 and any(
                atom.GetAtomicNum() == 1 for atom in mol.GetAtoms()
            )
            if smiles.count("*") == 2:
                # 默认 Morgan 不区分原子映射号。为双切片段的两个连接点引入不同原子类型，
                # 保留“哪端接哪端”；方向反转只交换前后片段，保留 mmpdb 的连接点配对。
                invariants = list(rdMolDescriptors.GetConnectivityInvariants(mol))
                for atom in mol.GetAtoms():
                    if atom.GetAtomicNum() == 0:
                        invariants[atom.GetIdx()] = 0xF0000000 + atom.GetAtomMapNum()
                bits = self._fragment_generator.GetFingerprintAsNumPy(mol, customAtomInvariants=invariants)
            else:
                bits = self._fragment_generator.GetFingerprintAsNumPy(mol)
            self._fragment_bits[smiles] = is_hydrogen, bits
