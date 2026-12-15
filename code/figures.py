"""从已完成的评分表生成误差、覆盖和分子对案例图。"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D
from chem_edges import MMP_ARMS, MCS_ARMS

matplotlib.use("Agg")
from matplotlib import image as mpl_image, pyplot as plt


ARMS = (
    ("scalar", "A  Scalar", "#637792"),
    ("ecfp_delta", "B  ECFP difference", "#B7703F"),
    ("ecfp_mmp", "C  ECFP difference + MMP", "#24796D"),
    ("ecfp_mcs70", "D  ECFP difference + MCS70", "#805A95"),
    ("mmp_only", "Single-cut MMP", "#467694"),
    ("mmp2_only", "One- or two-cut MMP", "#578247"),
    ("ecfp_mmp2", "ECFP difference + one- or two-cut MMP", "#9D6542"),
    ("mcs70_only", "MCS70 edits", "#826695"),
)
COHORTS = {
    "all": "All",
    "cliff": "Cliff",
    "noncliff": "Non-cliff",
    "cliff_covered": "Cliff with MMP",
    "cliff_uncovered": "Cliff without MMP",
}


def _save(figure, path: Path) -> None:
    with matplotlib.rc_context({"svg.fonttype": "none"}):
        figure.savefig(path.with_suffix(".png"), dpi=220, facecolor="white")
        figure.savefig(path.with_suffix(".svg"), facecolor="white")
    plt.close(figure)


def _plot_rmse(metrics: pd.DataFrame, folder: Path) -> None:
    names = dict(COHORTS)
    if "cliff_mcs_covered" in metrics.index:
        names.update(cliff_mcs_covered="Cliff with MCS", cliff_mcs_uncovered="Cliff without MCS")
    rows = metrics.loc[[key for key in names if key in metrics.index]]
    positions = np.arange(len(rows))
    figure, ax = plt.subplots(figsize=(9.3, 4.2), layout="constrained")
    arms = [item for item in ARMS if f"rmse_{item[0]}" in metrics]
    width = 0.72 / len(arms)
    for i, (arm, label, color) in enumerate(arms):
        ax.bar(positions + (i - (len(arms) - 1) / 2) * width, rows[f"rmse_{arm}"], width, color=color, label=label)
    ax.set_xticks(positions, [f"{names[key]}\nn = {n}" for key, n in rows["n"].items()], fontsize=8)
    ax.set_title("Test prediction error by cohort", loc="left", weight="bold")
    ax.set_ylabel("RMSE (pKi units)")
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, ncols=min(2, len(arms)))
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    _save(figure, folder / "rmse")


def _plot_coverage(metrics: pd.DataFrame, folder: Path, column: str, method: str, color: str) -> None:
    figure, ax = plt.subplots(figsize=(7.0, 2.9), layout="constrained")
    for row, key in enumerate(("cliff", "all")):
        total, covered = metrics.loc[key, ["n", column]].astype(int)
        fraction = covered / total if total else 0.0
        if total:
            ax.barh(row, 1.0, color="#E6EDF0", height=0.45)
            ax.barh(row, fraction, color=color, height=0.45)
        label = f"{covered}/{total} ({fraction:.1%})" if total else "NA (n = 0)"
        ax.text(1.03, row, label, va="center", fontsize=10)
    ax.set_yticks([0, 1], ["Cliff test rows", "All test rows"])
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlim(0, 1.31)
    ax.set_title(f"Queries with a directly matched {method} neighbor", loc="left", weight="bold")
    ax.spines[["top", "left", "right"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    filename = "coverage" if method == "MMP" else "coverage_mcs70"
    _save(figure, folder / filename)


def _piece_key(molecule: Chem.Mol) -> str:
    """统一 mmpdb 连接点编号及 RDKit 断键生成的同位素哑原子。"""
    labelled = Chem.Mol(molecule)
    for atom in labelled.GetAtoms():
        if atom.GetAtomicNum() == 0:
            atom.SetIsotope(0)
            atom.SetAtomMapNum(1)
    return Chem.MolToSmiles(labelled, isomericSmiles=True)


def _exact_cut(molecule: Chem.Mol, core: str, variable: str):
    """只接受能同时复现共有与可变片段、且原子映射唯一的单断键。"""
    size = molecule.GetNumAtoms()
    matches = set()
    for bond in molecule.GetBonds():
        if bond.IsInRing():
            continue
        index = bond.GetIdx()
        atom_maps = []
        try:
            cut = Chem.FragmentOnBonds(molecule, [index], dummyLabels=[(1, 1)])
            pieces = Chem.GetMolFrags(cut, asMols=True, fragsMolAtomMapping=atom_maps)
        except (RuntimeError, ValueError):
            continue
        if len(pieces) != 2:
            continue
        keys = [_piece_key(piece) for piece in pieces]
        for core_index, variable_index in ((0, 1), (1, 0)):
            if keys[core_index] == core and keys[variable_index] == variable:
                shared = tuple(sorted(atom for atom in atom_maps[core_index] if atom < size))
                edited = tuple(sorted(atom for atom in atom_maps[variable_index] if atom < size))
                matches.add((shared, edited, index))
    return next(iter(matches)) if len(matches) == 1 else None


def _draw_molecule(ax, smiles: str, core_smiles: str, variable_smiles: str, changed_color: tuple) -> str:
    molecule = Chem.MolFromSmiles(smiles)
    params = Chem.SmilesParserParams()
    params.removeHs = False
    core = Chem.MolFromSmiles(core_smiles, params)
    variable = Chem.MolFromSmiles(variable_smiles, params)
    if molecule is None:
        ax.text(0.5, 0.5, "Invalid molecule SMILES", ha="center", va="center", transform=ax.transAxes)
        return "Molecule unavailable"

    atom_colors, bond_colors = {}, {}
    note = "Atom mapping unverified; no highlights"
    variable_elements = {atom.GetAtomicNum() for atom in variable.GetAtoms()} if variable is not None else set()
    if 1 in variable_elements and variable_elements <= {0, 1}:
        note = "Hydrogen endpoint; no heavy fragment to highlight"
    elif core is not None and variable is not None:
        match = _exact_cut(molecule, _piece_key(core), _piece_key(variable))
        if match is not None:
            shared, edited, attachment = match
            atom_colors = dict.fromkeys(shared, (0.76, 0.84, 0.93))
            atom_colors.update(dict.fromkeys(edited, changed_color))
            bond_colors[attachment] = changed_color
            note = "Verified single-cut mapping"

    drawer = rdMolDraw2D.MolDraw2DCairo(640, 260)
    rdMolDraw2D.PrepareAndDrawMolecule(
        drawer, molecule, highlightAtoms=list(atom_colors), highlightBonds=list(bond_colors),
        highlightAtomColors=atom_colors, highlightBondColors=bond_colors,
    )
    drawer.FinishDrawing()
    ax.imshow(mpl_image.imread(BytesIO(drawer.GetDrawingText()), format="png"))
    return note


def _plot_cases(scored: pd.DataFrame, edges: pd.DataFrame, work: Path, folder: Path) -> None:
    structures = pd.read_csv(work / "structures.csv", dtype={"id": str}).set_index("id")["smiles"]
    activities = pd.read_csv(work / "development.csv", dtype={"id": str}).set_index("id")["pki"]
    ranked = scored.loc[(scored.cliff_mol == 1) & (scored.n_mmp_neighbors > 0)].dropna(
        subset=["pki", "scalar", "ecfp_delta", "ecfp_mmp"]
    ).copy()
    ranked["gain"] = (ranked.ecfp_delta - ranked.pki).abs() - (ranked.ecfp_mmp - ranked.pki).abs()
    # 固定相似度和分子 ID 的优先级。案例只在作图时使用测试实测值。
    matched_edges = edges.loc[edges.status == "matched"].sort_values(
        ["similarity", "ref_id"], ascending=[False, True]
    ).drop_duplicates("query_id").set_index("query_id")

    figure, axes = plt.subplots(2, 2, figsize=(10.6, 6.9), layout="constrained")
    figure.suptitle("MMP cases among covered cliff test rows", fontsize=15, weight="bold")
    for (name, subset, ascending), (left, right) in zip(
        (("Largest improvement", ranked[ranked.gain > 0], False),
         ("Largest deterioration", ranked[ranked.gain < 0], True)), axes
    ):
        left.set_axis_off()
        right.set_axis_off()
        if subset.empty:
            left.set_title(name, loc="left", weight="bold")
            left.text(0.0, 0.5, "No qualifying test row", transform=left.transAxes)
            continue
        row = subset.sort_values(["gain", "source_row"], ascending=[ascending, True]).iloc[0]
        left.set_title(f"{name}   |   |err(B)| − |err(C)|: {row.gain:+.3f}", loc="left", weight="bold")
        right.set_title(f"Test row {row.source_row}   |   Query pKi: {row.pki:.3f}", loc="left")
        if row.id not in matched_edges.index:
            left.text(0.0, 0.5, "The matched edge is absent from edges.csv", transform=left.transAxes)
            continue
        edge = matched_edges.loc[row.id]
        before, after = edge.from_smiles, edge.to_smiles
        source_note = _draw_molecule(left, structures.loc[edge.ref_id], edge.constant, before, (0.94, 0.67, 0.40))
        target_note = _draw_molecule(right, structures.loc[row.id], edge.constant, after, (0.49, 0.78, 0.71))
        left.text(
            0.0, -0.04, f"Reference pKi: {activities.loc[edge.ref_id]:.3f}   |   Tanimoto: {edge.similarity:.3f}\n"
            f"From: {before}\n{source_note}", transform=left.transAxes, fontsize=9, va="top",
        )
        right.text(
            0.0, -0.04, f"A: {row.scalar:.3f}   B: {row.ecfp_delta:.3f}   C: {row.ecfp_mmp:.3f}\n"
            f"To: {after}\n{target_note}", transform=right.transAxes, fontsize=9, va="top",
        )
    _save(figure, folder / "cases")


def plot_results(folder: Path, work: Path, expected_arms=None) -> None:
    """读取评分与结构 CSV，在结果目录生成三种图的 PNG 和 SVG。"""
    folder, work = Path(folder), Path(work)
    metrics = pd.read_csv(folder / "metrics.csv").set_index("cohort")
    scored = pd.read_csv(folder / "scored.csv", dtype={"id": str})
    metric_arms = {arm for arm, _, _ in ARMS if f"rmse_{arm}" in metrics}
    prediction_arms = {arm for arm, _, _ in ARMS if arm in scored}
    if ("rmse_mmp" in metrics or not metric_arms or metric_arms != prediction_arms or
            (expected_arms is not None and metric_arms != set(expected_arms))):
        raise ValueError("指标表、逐分子评分表和所选实验组不一致，请用同组配置重新评分后再绘图。")
    edges = pd.read_csv(folder / "edges.csv", dtype={"ref_id": str, "query_id": str}, keep_default_na=False)
    _plot_rmse(metrics, folder)
    if MMP_ARMS.intersection(metric_arms):
        _plot_coverage(metrics, folder, "n_covered", "MMP", ARMS[2][2])
    if MCS_ARMS.intersection(metric_arms):
        _plot_coverage(metrics, folder, "n_mcs_covered", "MCS70", ARMS[3][2])
    if all(arm in scored for arm in ("scalar", "ecfp_delta", "ecfp_mmp")):
        _plot_cases(scored, edges, work, folder)
