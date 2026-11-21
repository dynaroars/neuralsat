from dataclasses import replace
from unittest.mock import Mock, patch
import unittest
import torch
from neuralsat.settings import DEFAULTS
from neuralsat.common.budget import Budget
from neuralsat.abstraction.bounding.intervals.bounds import Bounds
from neuralsat.abstraction.bounding.intervals.propagation import propagate
from neuralsat.abstraction.bounding.intervals.refinement import refine
from neuralsat.abstraction.bounding.optimization.optimizer import optimize
from neuralsat.abstraction.constraints.affine.splits import constraints, initialize
from neuralsat.abstraction.constraints.domains.box import BoxDomain
from neuralsat.abstraction.representation.graph.sequential import from_sequential
from neuralsat.abstraction.representation.state.cache import BoundCache
from neuralsat.abstraction.bounding.mining.pool import ConflictPool
from neuralsat.abstraction.bounding.mining.recovery import recover
from neuralsat.abstraction.bounding.mining.inference import strengthen
from neuralsat.solver.tasks.verification import VerificationTask
from neuralsat.abstraction.bounding.mining.fresh_history import rebuild
from neuralsat.search.domains.batch import DomainBatch


class ReplayProblem:
    # Bound an actual scalar graph with the shared abstraction during original-scope replay.
    def __init__(self, graph):
        # Retain the graph and count proof bounds independently of direct interval-empty certificates.
        self.graph, self.domain, self.calls = graph, BoxDomain(), 0

    def bound(self, inputs, settings, budget, cache):
        # Compute a fresh lower certificate using propagated retained-phase intervals and ordinary CROWN.
        self.calls += 1
        terms = constraints(self.graph, inputs, cache, settings)
        values = refine(self.graph, inputs, settings, constraints=terms, cache=cache, budget=budget)
        batch = next(iter(inputs.values())).lower.shape[0]
        objective = {self.graph.nodes[-1].name: torch.ones(batch, 1, 1, device='cuda', dtype=torch.float64)}
        result = optimize(self.graph, values, objective, terms, settings=replace(settings, hidden_mining='disabled'),
                          budget=budget, warm_state=cache.state(('verification',)))
        cache.retain(('verification',), result)
        possible = result.lower.amin(1) <= 0
        return values, None, possible, result.lower.amin(1)


def fixture(batch=1):
    # Build .6 minus ReLU(ReLU(x) plus .5) over original roots with explicit phase slots.
    model = torch.nn.Sequential(torch.nn.Linear(1, 1), torch.nn.ReLU(), torch.nn.Linear(1, 1),
                                torch.nn.ReLU(), torch.nn.Linear(1, 1)).to(device='cuda', dtype=torch.float64)
    with torch.no_grad():
        for index, weight, bias in ((0, 1., 0.), (2, 1., .5), (4, -1., .6)):
            model[index].weight.fill_(weight)
            model[index].bias.fill_(bias)
    graph = from_sequential(model.requires_grad_(False))
    prototype = torch.ones(batch, 1, device='cuda', dtype=torch.float64)
    inputs = {'input': Bounds(-prototype, prototype)}
    settings = replace(DEFAULTS, hidden_mining='biccos', slope_dtype='float64', conflict_iterations=2,
                       conflict_recheck_iterations=0, slope_iterations=0, branch_iterations=0,
                       intermediate_iterations=0, optimize_intermediate=False, search_batch_size=1)
    cache = BoundCache()
    initialize(inputs, cache, settings)
    cache.retain_intervals(propagate(graph, inputs))
    cache.tensors['certified', ('verification',)] = prototype.new_full((batch, 1), -.9)
    root = DomainBatch.root(inputs, prototype[:, 0]*-.9, cache, settings)
    pool = ConflictPool(graph, inputs, settings)
    pool.root = root.select(torch.arange(batch, device='cuda'))
    source = root.select(torch.arange(batch, device='cuda'))
    source.tensors['cache', 'split', 'node'][:, :2] = torch.tensor([0, 1], device='cuda')
    return pool, ReplayProblem(graph), source


class RootScopeRecoveryTests(unittest.TestCase):
    # Recover original-root phase proofs without promoting restricted boxes or inherited empty flags.
    def setUp(self):
        # Use actual CUDA graph propagation and CROWN for recovered proof certificates.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required.')

    def test_phase_clipped_box_recovers_finite_original_scope_proof(self):
        # A box narrowed by x<=0 may share its proof only after replaying that full history at the root.
        pool, problem, source = fixture()
        source.tensors['cache', 'split', 'sign'][0, 0] = 1
        source.tensors['input_upper', 'input'].zero_()
        selected = torch.ones(1, device='cuda', dtype=torch.bool)
        pool.observe(source, selected)
        self.assertFalse(pool.records)
        recover(pool, problem, source, selected, Budget(None), set())
        self.assertEqual(problem.calls, 1)
        entry = next(entry for entries in pool.records.values() for entry in entries if entry is not None)
        self.assertEqual(len(entry[0]), 1)
        self.assertAlmostEqual(float(entry[1]), .1, places=6)

    def test_input_split_or_output_clipped_proof_cannot_escape(self):
        # An unjustified narrowed box and its inherited infinity cannot certify the original root.
        pool, problem, source = fixture()
        source.tensors['input_upper', 'input'].zero_()
        source.tensors['cache', 'certified', ('verification',)].fill_(torch.inf)
        source.tensors['cache', 'infeasible',] = torch.ones(1, device='cuda', dtype=torch.bool)
        pool.root.tensors['input_upper', 'input'].zero_()
        pool.root.tensors['cache', 'upper', 'input'].zero_()
        recover(pool, problem, source, torch.ones(1, device='cuda', dtype=torch.bool), Budget(None), set())
        self.assertFalse(pool.records)
        self.assertEqual(problem.calls, 1)

    def test_fresh_strict_contradiction_learns_unconditional_certificate(self):
        # Inactive ReLU(x) followed by an inactive ReLU(ReLU(x)+.5) is physically impossible.
        pool, problem, source = fixture()
        source.tensors['cache', 'split', 'sign'][0, :2] = 1
        pool.root.tensors['cache', 'certified', ('verification',)] = torch.zeros(1, 2, device='cuda', dtype=torch.float64)
        recover(pool, problem, source, torch.ones(1, device='cuda', dtype=torch.bool), Budget(None), set())
        self.assertEqual(problem.calls, 0)
        entry = next(entry for entries in pool.records.values() for entry in entries if entry is not None)
        self.assertTrue(bool(torch.isposinf(entry[1]).all()))
        self.assertEqual(entry[1].shape, (2,))

    def test_opposite_closed_zero_signs_are_not_empty(self):
        # The intersection x<=0 and x>=0 retains x=0 rather than manufacturing a geometric proof.
        pool, problem, source = fixture()
        source.tensors['cache', 'split', 'node'][0, :2] = 0
        source.tensors['cache', 'split', 'sign'][0, :2] = torch.tensor([1., -1.], device='cuda')
        _, _, empty = rebuild(pool, pool.root.select(torch.tensor([0], device='cuda')), source)
        self.assertFalse(bool(empty.any()))

    def test_corrupt_child_intervals_are_not_replayed(self):
        # Stale NaNs and contradictory child caches cannot become fresh root emptiness evidence.
        pool, problem, source = fixture()
        source.tensors['cache', 'upper', '2'].fill_(torch.nan)
        source.tensors['cache', 'infeasible',] = torch.ones(1, device='cuda', dtype=torch.bool)
        trial, _, empty = rebuild(pool, pool.root.select(torch.tensor([0], device='cuda')), source)
        self.assertFalse(bool(empty.any()))
        self.assertTrue(bool(torch.isfinite(trial.cache.tensors['upper', '2']).all()))

    def test_missing_fresh_certificates_do_not_reuse_old_ones(self):
        # An unfinished bound cannot publish inherited root or source scalar certificates.
        pool, problem, source = fixture()
        problem.bound = Mock(return_value=(None, None, torch.zeros(1, device='cuda', dtype=torch.bool), None))
        recover(pool, problem, source, torch.ones(1, device='cuda', dtype=torch.bool), Budget(None), set())
        self.assertFalse(pool.records)

    def test_reordered_roots_and_one_budget_charge(self):
        # Keep original IDs aligned across chunks and charge each participating root only once.
        pool, problem, source = fixture(2)
        source.tensors['cache', 'split', 'sign'][:, 0] = 1
        source = source.select(torch.tensor([1, 0, 1], device='cuda'))
        seen = set()
        recover(pool, problem, source, torch.ones(3, device='cuda', dtype=torch.bool), Budget(None), seen)
        self.assertEqual(pool.root_rounds, {0: 1, 1: 1})
        self.assertEqual(pool.round, 1)
        self.assertEqual(set(root for root, _ in pool.records), {0, 1})

    def task(self, pool, problem):
        # Bind the real task callbacks without repeating unrelated initial root optimization.
        task = VerificationTask.__new__(VerificationTask)
        task.problem, task.settings, task.budget = problem, pool.settings, Budget(None)
        task.mining, task.root, task.resources = pool, pool.root, {}
        task.assignment = None
        task.closed = torch.tensor(torch.inf, device='cuda', dtype=torch.float64)
        task.midpoints = Mock(search=Mock(return_value=None))
        return task

    def test_evaluate_recovers_a_scope_rejected_proof(self):
        # Actual task evaluation submits a clipped proved row to the independent original-root replay.
        pool, problem, source = fixture()
        source.tensors['cache', 'split', 'sign'][0, 0] = 1
        source.tensors['input_upper', 'input'].zero_()
        self.task(pool, problem).evaluate(source)
        self.assertTrue(pool.records)
        self.assertGreaterEqual(problem.calls, 2)

    def test_prune_recovers_infeasible_rows_even_when_possible_is_true(self):
        # An explicit empty interval cannot bypass learning merely because the output scorer kept it possible.
        pool, problem, source = fixture()
        source.tensors['cache', 'split', 'sign'][0, :2] = 1
        task = self.task(pool, problem)
        with patch.object(problem, 'bound', side_effect=mark_empty), patch(
                'neuralsat.solver.tasks.verification.complete', return_value=(torch.zeros(1, device='cuda', dtype=torch.bool), None)):
            task.evaluate(source)
        self.assertFalse(pool.records)
        remaining = task.prune(source)
        self.assertEqual(len(remaining), 0)
        self.assertTrue(pool.records)
        self.assertTrue(all(torch.isposinf(entry[1]).all() for bank in pool.records.values() for entry in bank if entry is not None))

    def test_recovery_and_shortening_share_last_budget_round(self):
        # Recovering a full history cannot consume the final round before the same call shortens its proof.
        pool, problem, source = fixture()
        pool.settings = replace(pool.settings, conflict_iterations=1)
        source.tensors['cache', 'split', 'sign'][0, :2] = 1
        selected = torch.ones(1, device='cuda', dtype=torch.bool)
        strengthen(pool, problem, source, selected, torch.zeros(1, device='cuda'),
                   torch.zeros(1, device='cuda'), Budget(None), full=selected)
        self.assertEqual(pool.root_rounds, {0: 1})
        self.assertEqual(pool.round, 1)
        self.assertGreaterEqual(problem.calls, 1)

    def test_expired_or_invalid_history_cannot_publish(self):
        # A missing proof budget or NaN threshold cannot produce unconditional certificates.
        pool, problem, source = fixture()
        source.tensors['cache', 'split', 'sign'][0, 0] = 1
        source.tensors['cache', 'split', 'point'][0, 0] = torch.nan
        recover(pool, problem, source, torch.ones(1, device='cuda', dtype=torch.bool), Budget(None), set())
        self.assertFalse(pool.records)
        self.assertEqual(problem.calls, 0)
        self.assertEqual(pool.root_rounds, {})


def mark_empty(inputs, settings, budget, cache):
    # Simulate an output scorer that leaves a fresh interval-infeasibility flag to task pruning.
    prototype = next(iter(inputs.values())).lower
    cache.tensors['infeasible',] = torch.ones(prototype.shape[0], device=prototype.device, dtype=torch.bool)
    return None, None, torch.ones(prototype.shape[0], device=prototype.device, dtype=torch.bool), prototype.new_zeros(prototype.shape[0])
