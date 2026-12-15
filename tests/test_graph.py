"""Small, offline invariants for the activity model, using synthetic labels and embeddings."""
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "code" / "diagnostics" / "five_runs"
sys.path[:0] = [str(RUNS), str(RUNS / "one_round")]
from activity_one import fresh, OneEvaluation
from chem_edges import ChemicalEdges
from episodes import two_hop_query
from train import make_graph


class GraphTests(unittest.TestCase):
    def setUp(self):
        cache = TemporaryDirectory()
        self.addCleanup(cache.cleanup)
        smiles = dict(A="Cc1ccccc1", B="Clc1ccccc1", C="Oc1ccccc1",
                      D="Fc1ccccc1", E="Brc1ccccc1")
        self.chem = ChemicalEdges(smiles, Path(cache.name), use_mmp=False)
        rng = np.random.default_rng(123)
        self.emb = {key: rng.normal(size=300) for key in smiles}
        self.labels = {"A": 0.1, "B": -0.7, "C": 1.3}

    def graph(self, **extra):
        return make_graph(list("ABC"), list("DE"), {**self.labels, **extra},
                          self.emb, self.chem, "ecfp_delta", "cpu", neighbors=2)

    def test_query_truth_cannot_change_inputs_or_predictions(self):
        clean = self.graph()
        changed = self.graph(D=98765, E=-12345)
        self.assertEqual(tuple(clean.node_features.shape), (5, 302))
        self.assertEqual(clean.node_features[clean.query_rows, -2:].count_nonzero(), 0)
        self.assertTrue(clean.node_features[:3, -1].eq(1).all())
        for key in ("node_features", "edge_index", "edge_attr", "init_edge_weight"):
            self.assertTrue(torch.equal(getattr(clean, key), getattr(changed, key)))
        model = fresh(11, "ecfp_delta", "cpu").eval()
        with torch.no_grad():
            torch.testing.assert_close(model(clean), model(changed), rtol=0, atol=0)

    def test_queries_do_not_send_messages_to_other_molecules(self):
        graph = self.graph()
        src, dst = graph.edge_index
        self.assertTrue((src[src != dst] < 3).all())
        sums = torch.zeros(5).index_add_(0, dst, graph.init_edge_weight)
        torch.testing.assert_close(sums, torch.ones(5))
        for query in graph.query_rows.tolist():
            local = two_hop_query(graph, query)
            self.assertEqual(set(local.node_ids) & set("DE"), {graph.node_ids[query]})

    def test_one_score_two_layers_and_batched_evaluation(self):
        graph = self.graph()
        model = fresh(11, "ecfp_delta", "cpu").eval()
        self.assertFalse(hasattr(model, "second_graph"))
        calls = []
        for module in (model.first_graph, model.gcn1, model.gcn2):
            hook = module.register_forward_hook(lambda m, args, output: calls.append(m))
            self.addCleanup(hook.remove)
        with torch.no_grad():
            model(graph)
            self.assertEqual(calls, [model.first_graph, model.gcn1, model.gcn2])
            expected = []
            for query in graph.query_rows.tolist():
                local = two_hop_query(graph, query)
                expected.append(model(local)[local.query_rows].item())
            actual = OneEvaluation(graph, "cpu").values(model)
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=2e-5)

    def test_signed_fingerprint_difference_reverses(self):
        direct = self.chem.features("A", "B", "ecfp_delta")
        self.assertTrue(direct.any())
        np.testing.assert_array_equal(direct, -self.chem.features("B", "A", "ecfp_delta"))

    def test_single_cut_query_has_structure_but_no_label(self):
        smiles = {"ref": "Cc1ccc(O)cc1", "query": "Oc1ccc(Cl)cc1"}
        with TemporaryDirectory() as folder:
            chem = ChemicalEdges(smiles, Path(folder), use_mmp=True)
            embeddings = {"ref": self.emb["A"], "query": self.emb["B"]}
            graph = make_graph(["ref"], ["query"], {"ref": 1.2, "query": 1234},
                               embeddings, chem, "ecfp_mmp", "cpu")
        src, dst = graph.edge_index
        edge, = graph.edge_attr[src != dst]
        self.assertEqual(edge.numel(), 1539)
        self.assertTrue(edge[:1024].any())
        self.assertEqual(edge[1024].item(), 1)
        self.assertEqual(graph.node_features[1, -2:].tolist(), [0.0, 0.0])
        self.assertTrue(graph.edge_attr[src == dst].eq(0).all())
        model = fresh(11, "ecfp_mmp", "cpu")
        output = model(graph)[graph.query_rows]
        output.sum().backward()
        for layer in (model.gcn1, model.gcn2):
            self.assertTrue(layer.edge_projection.weight.grad.abs().sum() > 0)
            self.assertTrue(layer.mmp_weight.grad.abs().sum() > 0)
