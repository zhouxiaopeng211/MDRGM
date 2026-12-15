"""将指定靶点的 MoleculeACE v3 CSV 拆为结构、开发、查询和计分表。"""

import csv
import hashlib
import io
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from urllib.request import urlopen
from uuid import uuid4

from rdkit import Chem, rdBase


MOLECULEACE_VERSION = "v3.0.0"
_OFFICIAL_URL = (
    "https://raw.githubusercontent.com/molML/MoleculeACE/"
    f"{MOLECULEACE_VERSION}/MoleculeACE/Data/benchmark_data"
)
_CSV_FIELDS = {"smiles", "exp_mean [nM]", "y", "cliff_mol", "split"}


def download_official_csv(target: str, destination: Path) -> Path:
    """下载固定 v3.0.0 的 Ki 表，destination 是 CSV 文件路径。"""
    if not re.fullmatch(r"CHEMBL[0-9]+_Ki", target):
        raise ValueError("官方靶点使用 CHEMBL2034_Ki 这样的文件名（不含 .csv）")
    destination = Path(destination)
    with urlopen(f"{_OFFICIAL_URL}/{target}.csv", timeout=30) as response:
        content = response.read()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(content)
    return destination


def _write_csv(path: Path, fields: tuple[str, ...], rows) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(fields)
        writer.writerows(rows)


def _read_ki(row: dict) -> tuple[float, float]:
    """从 nM 换算 pKi，并以原表 y 做独立单位核对。"""
    try:
        ki = float(row["exp_mean [nM]"])
        original_y = float(row["y"])
    except (TypeError, ValueError) as exc:
        raise ValueError("missing_or_nonnumeric_ki_or_y") from exc
    if not math.isfinite(ki) or ki <= 0 or not math.isfinite(original_y):
        raise ValueError("nonpositive_or_nonfinite_ki_or_y")
    pki = 9 - math.log10(ki)
    if not math.isclose(pki, original_y + 9, rel_tol=0, abs_tol=1e-4):
        raise ValueError("ki_y_unit_mismatch")
    return ki, pki


def prepare_data(csv_path: Path, target: str, output_dir: Path, seed=2026) -> None:
    """按身份拆分官方训练范围，保留官方测试行，source_row 从 0 开始。

    本地 CSV 使用同一列名和 nM 约定。结构表仅含规范 SMILES。开发表含
    训练与验证活性，验证 fold 为 0 至 4。查询表仅含 ID 和源行，测试活性
    与悬崖标记只出现在 test_truth.csv。不能评分的字段留空并记录原因。
    缺少必需列、官方测试没有有效结构、或无法划出五组验证时抛出异常。
    """
    csv_path, output_dir = Path(csv_path), Path(output_dir)
    target = target.strip()
    if not target:
        raise ValueError("target 不能为空")
    raw_bytes = csv_path.read_bytes()
    reader = csv.DictReader(io.StringIO(raw_bytes.decode("utf-8-sig"), newline=""))
    missing = _CSV_FIELDS.difference(reader.fieldnames or [])
    if missing:
        raise ValueError(f"缺少 MoleculeACE CSV 列：{', '.join(sorted(missing))}")

    structures = {}
    train_measurements = defaultdict(list)
    test_queries, test_truth, issues, source_rows = [], [], [], []
    counts = Counter()

    for source_row, row in enumerate(reader):
        split = (row["split"] or "").strip().lower()
        raw_smiles = (row["smiles"] or "").strip()
        if split not in {"train", "test"}:
            counts["invalid_split_rows"] += 1
            issues.append((source_row, "", split, "invalid_split"))
            source_rows.append((source_row, "", split, raw_smiles))
            continue
        counts[f"official_{split}_rows"] += 1
        with rdBase.BlockLogs():
            molecule = Chem.MolFromSmiles(raw_smiles)
        if molecule is None or molecule.GetNumAtoms() == 0:
            counts[f"invalid_{split}_structures"] += 1
            issues.append((source_row, "", split, "invalid_smiles"))
            source_rows.append((source_row, "", split, raw_smiles))
            continue

        smiles = Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)
        identifier = hashlib.sha256(f"{target}\0{smiles}".encode("utf-8")).hexdigest()
        structures[identifier] = smiles
        source_rows.append((source_row, identifier, split, raw_smiles))

        # 测试标记只用于组装独立真值表，活性缺失不会影响测试结构和划分。
        try:
            ki, pki = _read_ki(row)
        except ValueError as exc:
            counts[f"invalid_{split}_activity_rows"] += 1
            issues.append((source_row, identifier, split, str(exc)))
            ki, pki = None, ""

        if split == "test":
            cliff = (row["cliff_mol"] or "").strip()
            if cliff not in {"0", "1", "0.0", "1.0"}:
                issues.append((source_row, identifier, split, "invalid_cliff_mol"))
                cliff = ""
            else:
                cliff = int(float(cliff))
            test_queries.append((identifier, source_row))
            test_truth.append((source_row, identifier, pki, cliff))
        elif ki is not None:
            train_measurements[identifier].append((source_row, ki))

    test_ids = {identifier for identifier, _ in test_queries}
    if not test_ids:
        raise ValueError("没有可解析结构的官方测试行")
    counts["test_duplicate_rows"] = len(test_queries) - len(test_ids)
    overlap = test_ids.intersection(train_measurements)
    counts["removed_cross_split_ids"] = len(overlap)
    for identifier in sorted(overlap):
        for source_row, _ in train_measurements.pop(identifier):
            issues.append((source_row, identifier, "train", "official_test_identity_priority"))

    activities = {}
    for identifier, measurements in train_measurements.items():
        values = [ki for _, ki in measurements]
        mean_ki = math.fsum(ki / len(values) for ki in values)
        activities[identifier] = 9 - math.log10(mean_ki)
        if len(values) > 1:
            counts["development_duplicate_ids"] += 1
            conflict = not math.isclose(min(values), max(values), rel_tol=1e-7)
            counts["development_conflicting_ids"] += int(conflict)
            reason = "duplicate_conflicting_ki" if conflict else "duplicate_ki"
            issues.extend((source_row, identifier, "train", reason) for source_row, _ in measurements)

    ids = sorted(activities)
    rng = random.Random(seed)
    rng.shuffle(ids)
    validation_size = math.ceil(len(ids) * 0.20)
    if validation_size < 5 or validation_size >= len(ids):
        raise ValueError("开发身份数不足，按 20% 划出的验证集须至少有 5 个身份且训练集非空")
    validation_folds = {identifier: i % 5 for i, identifier in enumerate(ids[:validation_size])}
    training_ids = set(ids[validation_size:])
    development = [
        (identifier, "train", activities[identifier], "")
        if identifier in training_ids else
        (identifier, "val", activities[identifier], validation_folds[identifier])
        for identifier in sorted(ids)
    ]
    manifest = {
        "target": target,
        "moleculeace_format_version": MOLECULEACE_VERSION,
        "source_file": str(csv_path.resolve()),
        "source_sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "source_row_base": 0,
        "rdkit_version": rdBase.rdkitVersion,
        "seed": seed,
        "source_rows": len(source_rows),
        "structures": len(structures),
        "train_ids": len(training_ids),
        "val_ids": validation_size,
        "test_ids": len(test_ids),
        "val_fold_sizes": [sum(fold == i for fold in validation_folds.values()) for i in range(5)],
        "identity_intersection_sizes": {
            "train_val": len(training_ids.intersection(validation_folds)),
            "train_test": len(training_ids.intersection(test_ids)),
            "val_test": len(test_ids.intersection(validation_folds)),
        },
        "counts": dict(counts),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    stage = output_dir / f".data-{uuid4().hex}"
    stage.mkdir()
    try:
        _write_csv(stage / "structures.csv", ("id", "smiles"), sorted(structures.items()))
        _write_csv(stage / "development.csv", ("id", "split", "pki", "fold"), development)
        _write_csv(stage / "test_queries.csv", ("id", "source_row"), test_queries)
        _write_csv(stage / "test_truth.csv", ("source_row", "id", "pki", "cliff_mol"), test_truth)
        _write_csv(stage / "data_issues.csv", ("source_row", "id", "original_split", "reason"), sorted(issues))
        _write_csv(stage / "source_rows.csv", ("source_row", "id", "original_split", "raw_smiles"), source_rows)
        manifest_file = stage / "data_manifest.json"
        manifest_file.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        for file in stage.iterdir():
            if file == manifest_file:
                continue
            file.replace(output_dir / file.name)
        manifest_file.replace(output_dir / manifest_file.name)
    finally:
        for file in stage.iterdir():
            file.unlink()
        stage.rmdir()
