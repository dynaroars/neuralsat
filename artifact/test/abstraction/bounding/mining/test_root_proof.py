from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch
import unittest
import torch
from neuralsat.settings import DEFAULTS
from neuralsat.common.budget import Budget
from neuralsat.abstraction.bounding.intervals.bounds import Bounds
from neuralsat.abstraction.bounding.intervals.propagation import propagate
from neuralsat.abstraction.bounding.optimization.optimizer import optimize
from neuralsat.abstraction.constraints.affine.splits import constraints
from neuralsat.abstraction.representation.graph.sequential import from_sequential
from neuralsat.abstraction.representation.graph.structure import Graph, Node
from neuralsat.abstraction.representation.state.cache import BoundCache
from neuralsat.abstraction.bounding.mining.root_proof import prove
from neuralsat.search.domains.batch import DomainBatch


class ProofProblem:
    # Exercise root inference through the shared CROWN optimizer with frozen interval inputs.
    def __init__(self, graph):
        # Record all bound calls for the one-pass and interval-provenance assertions.
        self.graph = graph
        self.calls = []

    def bound(self, inputs, settings, budget, cache):
        # Optimize the scalar output under the supplied root-valid planes and split inequalities.
        self.calls.append((settings, {key: value.clone() for key, value in cache.tensors.items()}))
        bounds = {name: cache.restore(name) for name in (*self.graph.inputs, *(node.name for node in self.graph.nodes))}
        objective = {self.graph.nodes[-1].name: torch.ones(1, 1, 1, device='cuda', dtype=torch.float64)}
        result = optimize(self.graph, bounds, objective, constraints(self.graph, inputs, cache, settings),
                          settings=replace(settings, hidden_mining='disabled'), budget=budget,
                          warm_state=cache.state(('verification',)))
        cache.retain(('verification',), result)
        possible = result.lower.amin(1) <= 0
        return result.lower.amin(1), None, possible, None


def fixture(weights, direct=False):
    # Build a two-neuron root domain and a deliberately stronger phase-clamped child cache.
    model = torch.nn.Sequential(torch.nn.ReLU(), torch.nn.Linear(2, 1)).to(device='cuda', dtype=torch.float64)
    with torch.no_grad():
        model[1].weight.copy_(torch.tensor([weights], device='cuda'))
        model[1].bias.fill_(.5)
    graph = from_sequential(model)
    if direct:
        graph = Graph(graph.inputs, (graph.nodes[0], Node(graph.nodes[1].name, graph.nodes[1].operator, graph.inputs)))
    inputs = {'input': Bounds(-torch.ones(1, 2, device='cuda', dtype=torch.float64), torch.ones(1, 2, device='cuda', dtype=torch.float64))}
    settings = replace(DEFAULTS, conflict_proof='root', hidden_mining='biccos', conflict_recheck_iterations=60,
                       slope_dtype='float64', optimize_intermediate=False, search_batch_size=1)
    cache = BoundCache()
    cache.retain_intervals(propagate(graph, inputs))
    cache.tensors['certified', ('stale',)] = torch.ones(1, 1, device='cuda')
    root = DomainBatch.root(inputs, torch.zeros(1, device='cuda'), cache, settings)
    source = root.select(torch.tensor([0], device='cuda'))
    source.tensors['bound',].fill_(100.)
    for name, value in {'node': [[0, 0]], 'coordinate': [[0, 1]], 'point': [[0., 0.]], 'sign': [[1., -1.]]}.items():
        source.tensors['cache', 'split', name] = torch.tensor(value, device='cuda')
    source.tensors['cache', 'upper', 'input'][0, 0] = 0
    source.tensors['cache', 'lower', 'input'][0, 1] = 0
    source.tensors['cache', 'certified', ('stale',)] = torch.ones(1, 1, device='cuda')
    source.tensors['cache', 'beta', ('stale',), '__activation_splits'] = torch.tensor([[[0., 1.]]], device='cuda')
    pool = SimpleNamespace(root=root, settings=settings, apply=Mock(), observe=Mock(), root_rounds={}, round=0)
    return pool, ProofProblem(graph), source


class RootProofTests(unittest.TestCase):
    # Protect root-plane conflict inference against dropped phase assumptions and stale certificates.
    def setUp(self):
        # Require the same CUDA execution path used by production bound optimization.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required.')

    def test_phase_bound_cannot_justify_dropped_literal(self):
        # Reject the unsound y-only clause for .5-ReLU(x)+ReLU(y) when x can become positive.
        pool, problem, source = fixture((-1., 1.))
        prove(pool, problem, source, torch.tensor([True], device='cuda'), source.tensors['bound',], None, Budget(None))
        self.assertIn(len(problem.calls), (1, 2))
        for trial, selected in (call.args for call in pool.observe.call_args_list):
            if bool(selected.any()):
                self.assertNotEqual(trial.cache.tensors['split', 'sign'].tolist(), [[0., -1.]])
        configured, captured = problem.calls[0]
        self.assertFalse(configured.refine_children)
        self.assertFalse(configured.optimize_intermediate)
        self.assertEqual(configured.intermediate_iterations, 0)
        self.assertEqual(configured.clipping, 'disabled')
        self.assertEqual(captured['upper', 'input'][0, 0].item(), 1.)
        self.assertEqual(captured['lower', 'input'][0, 1].item(), -1.)
        self.assertFalse(any(key[0] == 'certified' for key in captured))
        self.assertEqual(source.cache.tensors['upper', 'input'][0, 0].item(), 0.)
        self.assertEqual(pool.root.cache.tensors['upper', 'input'][0, 0].item(), 1.)

    def test_irrelevant_split_is_removed_with_fixed_replay(self):
        # Drop the unused x split while retaining the positive multiplier proving .5+y on y>=0.
        pool, problem, source = fixture((0., 1.), direct=True)
        prove(pool, problem, source, torch.tensor([True], device='cuda'), source.tensors['bound',], None, Budget(None))
        self.assertEqual(len(problem.calls), 2)
        self.assertEqual(problem.calls[1][0].slope_iterations, 0)
        self.assertEqual(problem.calls[1][0].branch_iterations, 0)
        trial, selected = pool.observe.call_args.args
        self.assertTrue(bool(selected.all()))
        self.assertEqual(trial.cache.tensors['split', 'sign'].tolist(), [[0., -1.]])
        self.assertNotIn(('certified', ('stale',)), trial.cache.tensors)

    def test_expired_budget_and_missing_root_do_not_prove(self):
        # Avoid inference work after timeout or for a domain without an original root snapshot.
        pool, problem, source = fixture((0., 1.))
        selected = torch.tensor([True], device='cuda')
        prove(pool, problem, source, selected, source.tensors['bound',], None, Budget(0))
        source.tensors['objective',].fill_(99)
        prove(pool, problem, source, selected, source.tensors['bound',], None, Budget(None))
        self.assertEqual(problem.calls, [])
        pool.observe.assert_not_called()

    def test_unfinished_pass_cannot_reuse_certificates(self):
        # Publish nothing when a partially started bound call leaves no fresh objective certificate.
        pool, _, source = fixture((0., 1.))
        problem = SimpleNamespace(bound=Mock(return_value=(None, None, torch.tensor([False], device='cuda'), None)))
        prove(pool, problem, source, torch.tensor([True], device='cuda'), source.tensors['bound',], None, Budget(None))
        pool.observe.assert_not_called()

    def test_missing_support_cannot_publish_unsound_clause(self):
        # Recheck an intentionally corrupted support mask before accepting any shortened clause.
        pool, problem, source = fixture((0., 1.), direct=True)
        missing = torch.zeros_like(source.cache.tensors['split', 'sign'], dtype=torch.bool)
        with patch('neuralsat.abstraction.bounding.mining.root_proof.multipliers', return_value=missing):
            prove(pool, problem, source, torch.tensor([True], device='cuda'), source.tensors['bound',], None, Budget(None))
        self.assertEqual(len(problem.calls), 2)
        self.assertEqual(problem.calls[1][0].slope_iterations, 0)
        for trial, selected in (call.args for call in pool.observe.call_args_list):
            self.assertFalse(bool(selected.any()))
            self.assertLess(trial.cache.tensors['certified', ('verification',)].item(), 0.)

    def test_failed_first_proof_skips_replay(self):
        # Avoid replaying a root proof that cannot exclude the original full phase history.
        pool, problem, source = fixture((0., -2.), direct=True)
        prove(pool, problem, source, torch.tensor([True], device='cuda'), source.tensors['bound',], None, Budget(None))
        self.assertEqual(len(problem.calls), 1)
        pool.observe.assert_not_called()
