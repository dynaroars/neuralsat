from dataclasses import replace
import unittest
import torch
import neuralsat as ns
from neuralsat.settings import DEFAULTS
from neuralsat.common.budget import Budget
from neuralsat.common.discovery import discover
from neuralsat.compiler.verification.clauses import groups
from neuralsat.compiler.verification.packing import pack
from neuralsat.search.domains.batch import DomainBatch
from neuralsat.search.policies.fsb import FSB
from neuralsat.abstraction.bounding.mining.pool import ConflictPool
from neuralsat.abstraction.bounding.mining.history import restore
from neuralsat.abstraction.bounding.mining.inference import recheck


def model():
    # Compute .1 minus ReLU(ReLU(x) plus z minus .5) with stable relays for z.
    network = torch.nn.Sequential(torch.nn.Linear(2, 3), torch.nn.ReLU(), torch.nn.Linear(3, 1),
                                  torch.nn.ReLU(), torch.nn.Linear(1, 1)).cuda().double()
    with torch.no_grad():
        network[0].weight.copy_(torch.tensor([[1., 0.], [0., 1.], [0., -1.]], device='cuda'))
        network[0].bias.copy_(torch.tensor([0., 1., 1.], device='cuda'))
        network[2].weight.copy_(torch.tensor([[1., .5, -.5]], device='cuda'))
        network[2].bias.fill_(-.5)
        network[4].weight.fill_(-1.)
        network[4].bias.fill_(.1)
    return network.requires_grad_(False)


class RecheckIntervalTests(unittest.TestCase):
    # Recover downstream phase implications from retained histories without importing dropped child bounds.
    def setUp(self):
        # Compile the real network predicate and establish an unrefined original root certificate.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required.')
        discover('neuralsat.compiler.lowering.handlers')
        self.settings = replace(DEFAULTS, hidden_mining='biccos', slope_iterations=0, branch_iterations=0,
                                conflict_recheck_iterations=0, optimize_intermediate=False, child_interval_policy='fixed')
        self.network = model()
        network = ns.Network('conditional', inputs={'input': (1, 2)}, outputs={'scores': (1, 1)}, source=self.network)
        x = ns.Tensor('x', shape=(1, 2))
        lower = torch.tensor([[-1., -.25]], device='cuda', dtype=torch.float64)
        upper = torch.tensor([[1., .25]], device='cuda', dtype=torch.float64)
        specification = ns.Specification(ns.In(x, ns.Box(lower, upper)), ns.All(network(x) <= 0))
        clauses, = list(groups(specification, self.settings, Budget(None)))
        self.problem, self.inputs, cache = pack(clauses, self.settings)
        FSB().prepare(self.inputs, cache, self.settings)
        _, _, _, lower = self.problem.bound(self.inputs, self.settings, Budget(None), cache)
        self.root = DomainBatch.root(self.inputs, lower, cache, self.settings)
        self.names = tuple(dict.fromkeys(name for node in self.problem.graph.nodes
                                         for name in node.operator.branch_inputs(node.parents)))
        source = self.root.select(torch.tensor([0], device='cuda'))
        source.tensors['cache', 'split', 'node'][0, :2] = torch.tensor([0, 1], device='cuda')
        source.tensors['cache', 'split', 'coordinate'][0, :2] = 0
        source.tensors['cache', 'split', 'sign'][0, :2] = 1
        source.tensors['cache', 'split', 'score'][0, :2] = torch.tensor([1., .1], device='cuda')
        both = source.cache.tensors['split', 'sign'] != 0
        self.source = restore(self.root.select(torch.tensor([0], device='cuda')), source, both, self.names)
        cache = self.source.cache
        _, _, possible, lower = self.problem.bound(self.source.inputs, self.settings, Budget(None), cache)
        self.source.retain(cache)
        self.source.tensors['bound',] = lower
        self.assertFalse(bool(possible.any()))

    def bound(self, keep, policy):
        # Rebuild each trial from the original root before choosing its interval propagation policy.
        mask = torch.zeros_like(self.source.cache.tensors['split', 'sign'], dtype=torch.bool)
        mask[0, :2] = torch.tensor(keep, device='cuda')
        trial = restore(self.root.select(torch.tensor([0], device='cuda')), self.source, mask, self.names)
        configured = replace(self.settings, child_interval_policy=policy)
        _, _, possible, lower = self.problem.bound(trial.inputs, configured, Budget(None), trial.cache)
        return possible, lower

    def test_retained_phase_propagates_and_dropped_phase_does_not_leak(self):
        # One retained sign proves the property only after deriving its downstream inactive activation.
        _, fixed = self.bound([True, False], 'fixed')
        possible, propagated = self.bound([True, False], 'propagated')
        self.assertAlmostEqual(float(fixed), -.15, places=6)
        self.assertAlmostEqual(float(propagated), .1, places=6)
        self.assertFalse(bool(possible.any()))
        possible, removed = self.bound([False, False], 'propagated')
        self.assertTrue(bool(possible.all()))
        self.assertLess(float(removed), 0.)
        self.assertLess(float(self.network(torch.tensor([[1., .25]], device='cuda', dtype=torch.float64))), 0.)

    def test_real_recheck_learns_the_shorter_certified_history(self):
        # Learn the valid one-literal cut through the actual inference path while rejecting an empty history.
        for policy, expected in (('fixed', False), ('propagated', True)):
            settings = replace(self.settings, conflict_interval_policy=policy)
            pool = ConflictPool(self.problem.graph, self.inputs, settings)
            pool.root = self.root
            recheck(pool, self.problem, self.source, torch.ones(1, device='cuda', dtype=torch.bool),
                    self.source.tensors['bound',], self.root.tensors['bound',], Budget(None))
            clauses = [entry for entries in pool.records.values() for entry in entries if entry is not None]
            self.assertEqual(bool(clauses), expected)
            self.assertTrue(all(len(literals) == 1 and bool((certificate > 0).all()) for literals, certificate in clauses))
