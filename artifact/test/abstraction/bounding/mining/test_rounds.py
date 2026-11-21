from dataclasses import replace
from types import SimpleNamespace
import unittest
import torch
from neuralsat.settings import DEFAULTS
from neuralsat.abstraction.bounding.mining.rounds import eligible, attempted
from neuralsat.abstraction.bounding.mining.inference import strengthen


class InferenceRoundTests(unittest.TestCase):
    # Keep proof budgets independent across original roots and free of empty inference calls.
    def setUp(self):
        # Use noncontiguous original identities to expose accidental row-index accounting.
        self.pool = SimpleNamespace(settings=replace(DEFAULTS, conflict_iterations=1), root_rounds={}, round=0)
        self.identities = [17, 4, 17, 91]
        self.lookup = {4: 0, 17: 1}
        self.selected = torch.ones(4, dtype=torch.bool)

    def test_one_root_cannot_exhaust_another(self):
        # Admit the remaining root while preserving original candidate row indices.
        attempted(self.pool, [17, 17], set())
        self.assertEqual(eligible(self.pool, self.identities, self.selected, self.lookup), [1])
        self.assertEqual(self.pool.root_rounds, {17: 1})

    def test_chunks_charge_each_root_once(self):
        # Count repeated root chunks once while charging a root first encountered later.
        seen = set()
        attempted(self.pool, [17], seen)
        attempted(self.pool, [17, 4], seen)
        attempted(self.pool, [4], seen)
        self.assertEqual(self.pool.root_rounds, {17: 1, 4: 1})
        self.assertEqual(self.pool.round, 1)

    def test_empty_proposals_do_not_consume_rounds(self):
        # Leave counters untouched when no child supplies a proof to shorten.
        self.pool.root = object()
        batch = SimpleNamespace(cache=SimpleNamespace(tensors={}))
        strengthen(self.pool, None, batch, torch.zeros(4, dtype=torch.bool),
                   torch.zeros(4), torch.zeros(4), SimpleNamespace(expired=False))
        self.assertEqual(self.pool.root_rounds, {})
        self.assertEqual(self.pool.round, 0)
        self.assertEqual(eligible(self.pool, self.identities, torch.zeros(4, dtype=torch.bool), self.lookup), [])

    def test_expired_calls_do_not_consume_rounds(self):
        # Avoid budget changes when execution ends before any proof attempt.
        self.pool.root = object()
        batch = SimpleNamespace(cache=SimpleNamespace(tensors={}))
        strengthen(self.pool, None, batch, self.selected, torch.zeros(4), torch.zeros(4), SimpleNamespace(expired=True))
        self.assertEqual(self.pool.root_rounds, {})
        self.assertEqual(self.pool.round, 0)

    def test_full_history_learning_survives_proof_limit(self):
        # Keep admitting already certified full histories after optional shortening reaches its limit.
        from .test_pool import ConflictPoolTests
        from neuralsat.abstraction.bounding.mining.pool import ConflictPool
        fixture = ConflictPoolTests()
        fixture.setUp()
        pool = ConflictPool(fixture.graph, fixture.inputs, fixture.settings)
        pool.root_rounds[0] = fixture.settings.conflict_iterations
        pool.round = fixture.settings.conflict_iterations
        pool.observe(fixture.batch, fixture.selected)
        self.assertTrue(pool.records[0, ('verification',)])
