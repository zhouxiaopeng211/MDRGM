"""Verify the archived per-seed results and both landing pages without molecular data."""
import csv
import statistics
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEEDS = ("11", "22", "33", "44", "55")


def rows(name):
    with (ROOT / "results" / name).open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


class BenchmarkTests(unittest.TestCase):
    def test_scores_match_one_round_archive(self):
        source = {(r["dataset"], r["cohort"], r["model"], r["seed"]): float(r["score"])
                  for r in rows("rounds_paired_seeds.csv")}
        table = rows("benchmarks.csv")
        self.assertEqual(len({(r["dataset"], r["model"], r["cohort"]) for r in table}), 88)
        for r in table:
            scores = [float(r["seed_" + s]) for s in SEEDS]
            self.assertAlmostEqual(float(r["mean"]), statistics.mean(scores), places=12)
            self.assertAlmostEqual(float(r["sd"]), statistics.stdev(scores), places=12)
            if r["model"] in ("A", "B", "C"):
                cohort = {"cliff": "悬崖", "all": "全部"}[r["cohort"]]
                for s, value in zip(SEEDS, scores):
                    self.assertEqual(value, source[r["dataset"], cohort, r["model"], s])

    def test_readme_values_match_benchmarks(self):
        values = {(r["dataset"], r["cohort"], r["model"]):
                  f"{float(r['mean']):.4f} ± {float(r['sd']):.4f}"
                  for r in rows("benchmarks.csv")}
        for name in ("README.md", "README.zh-CN.md"):
            lines = (ROOT / name).read_text(encoding="utf-8").splitlines()
            for dataset in ("GR", "GSK3β", "H1", "MDM2", "ESOL", "BBBP", "Tox21"):
                line, = [line for line in lines if line.startswith(f"| {dataset} |")]
                scores = [x.strip(" *") for x in line.split("|") if "±" in x]
                activity = dataset in ("GR", "GSK3β", "H1", "MDM2")
                expected = [values[dataset, "cliff" if activity else "all", m] for m in "ABC"]
                if activity:
                    expected.append(values[dataset, "all", "C"])
                self.assertEqual(scores, expected, (name, dataset))
