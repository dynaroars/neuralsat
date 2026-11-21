from dataclasses import replace
import unittest
import torch
import neuralsat as ns
from neuralsat.settings import DEFAULTS
from neuralsat.search.bab import run
from neuralsat.search.exploration.archive import Archive
from neuralsat.search.exploration.diverse_task import DiverseTask
from neuralsat.search.policies.fsb import FSB
from neuralsat.search.policies.alternatives import alternatives
from artifact.test.search import test_activation
from .diverse_fixture import root, Task, Policy


class WitnessTask(Task):
    # Return a witness during auxiliary work while preserving the original roots for bound reporting.
    def evaluate(self, batch):
        # Record the explored objectives before producing a concrete original-box midpoint.
        super().evaluate(batch)
        self.assignment = {'x': batch.tensors['input_lower', 'x'][0]}


class PartialProofTask(Task):
    # Close the selected grandchildren while leaving discarded alternative siblings unresolved.
    def evaluate(self, batch):
        # Model exact terminal certificates only after the second exploratory split.
        super().evaluate(batch)
        terminal = batch.tensors['depth',] >= 2
        batch.tensors['terminal',] = terminal
        batch.tensors['bound',][terminal] = .5


class DiverseExecutionTests(unittest.TestCase):
    # Check shared-loop timeout, heuristic beam loss, root isolation, and vector optimization coverage.
    def setUp(self):
        # Use a one-row beam to force discarded alternatives while retaining archived complete covers.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required.')
        self.settings = replace(DEFAULTS, exploration='diverse', exploration_rounds=1,
                                exploration_batch_size=1, exploration_root_alternatives=2,
                                exploration_alternatives=1, domain_pin_memory=False)

    def test_beam_retains_complete_cover(self):
        # Retaining one work item still restores both siblings of its selected alternative.
        task = Task(root(), self.settings)
        result = run(task, Policy(), self.settings, task.budget)
        self.assertEqual(len(result.storage), 2)
        lower = result.storage.values(('input_lower', 'x'))
        upper = result.storage.values(('input_upper', 'x'))
        self.assertEqual(float((upper-lower).prod(1).sum()), 1.)
        self.assertEqual(result.reason, 'domain_limit')
        self.assertEqual(result.splits, 2)

    def test_timeout_before_evaluation_preserves_all_roots(self):
        # Expiry after creating alternatives restores the original root and every unvisited objective.
        task = Task(root(2), self.settings)
        result = run(task, Policy(expire=True), self.settings, task.budget)
        self.assertEqual(result.reason, 'timeout')
        self.assertEqual(sorted(result.storage.values(('objective',)).tolist()), [0, 1])
        torch.testing.assert_close(result.storage.values(('input_upper', 'x')), torch.ones((2, 2), dtype=torch.float64))
        self.assertEqual(task.evaluated, [])

    def test_each_root_gets_independent_exploration(self):
        # A difficult first root cannot consume the configured rounds of every later objective.
        task = Task(root(2), self.settings)
        result = run(task, Policy(), self.settings, task.budget)
        self.assertEqual(set(task.evaluated), {0, 1})
        self.assertEqual(result.splits, 4)
        self.assertEqual(len(result.storage), 4)

    def test_auxiliary_closed_accounting_is_scoped(self):
        # A discarded alternative's closed bound cannot leak into the original covering task.
        task = Task(root(), self.settings)
        archive = Archive(task.root, self.settings, task)
        temporary = DiverseTask(task, task.root, archive, self.settings)
        task.root.tensors['terminal',].fill_(True)
        task.root.tensors['bound',].fill_(.25)
        temporary.prune(task.root)
        self.assertTrue(torch.isinf(task.closed))
        self.assertEqual(float(archive.closed[0]), .25)

    def test_vector_optimization_preserves_cover(self):
        # Use task-provided upper-bound accounting to preserve all components of an optimization objective.
        fixture = test_activation.ActivationTests()
        fixture.setUp()
        settings = replace(self.settings, search_splits=4, exploration_batch_size=2)
        fixture.task.settings = settings
        result = run(fixture.task, FSB(), settings, fixture.budget)
        torch.testing.assert_close(result.upperbound, fixture.root.upper)

    def test_witness_keeps_current_and_unvisited_root_cover(self):
        # A witness found in auxiliary work must not replace the complete reporting cover with an empty frontier.
        task = WitnessTask(root(2), self.settings)
        result = run(task, Policy(), self.settings, task.budget)
        self.assertEqual(result.reason, 'witness')
        self.assertEqual(set(result.storage.values(('objective',)).tolist()), {0, 1})
        self.assertEqual(float(result.storage.values(('bound',)).amin()), -10.)

    def test_work_exhaustion_does_not_prove_discarded_siblings(self):
        # Exhausting the selected beam leaves an archived unproven sibling in the ordinary search cover.
        settings = replace(self.settings, exploration_rounds=2)
        task = PartialProofTask(root(), settings)
        result = run(task, Policy(), settings, task.budget)
        self.assertEqual(result.reason, 'domain_limit')
        self.assertGreater(len(result.storage), 0)
        self.assertLess(float(result.storage.values(('bound',)).amin()), 0.)

    def test_public_solver_witness(self):
        # Return a point satisfying the original predicate through the public diverse-search interface.
        network = ns.Network('relu', inputs={'input': (1, 1)}, outputs={'scores': (1, 1)},
                             source=torch.nn.Sequential(torch.nn.ReLU()).cuda())
        x = ns.Tensor('x', shape=(1, 1))
        solver = ns.Solver(timeout=20, settings=replace(self.settings, slope_iterations=3, branch_iterations=5))
        solver.add(ns.In(x, ns.Box(-1, 1)), ns.All(network(x) > .75))
        self.assertEqual(solver.check(), 'sat')
        self.assertGreater(solver.model()['x'].item(), .75)
        self.assertFalse(torch.isposinf(solver.lowerbound).any())

    def test_empty_optimization_alternatives_keep_root(self):
        # An exhausted split allowance must preserve vector objectives without reducing an empty tensor.
        fixture = test_activation.ActivationTests()
        fixture.setUp()
        fixture.task.remaining_splits = 0
        archive = Archive(fixture.task.root, self.settings, fixture.task)
        result = alternatives(FSB(), fixture.task.root, fixture.task, 2)
        archive.add(fixture.task.root, result)
        self.assertEqual(len(archive.rows), 1)
