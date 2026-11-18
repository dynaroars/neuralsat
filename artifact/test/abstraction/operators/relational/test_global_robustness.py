from dataclasses import replace
import unittest
import torch
import neuralsat as ns
from neuralsat.abstraction import Bounds, backward
from neuralsat.abstraction.operators import ReLU
from neuralsat.abstraction.operators.reduction import Minimum
from neuralsat.abstraction.bounding.optimization.parameters import initialize
from neuralsat.compiler import lower_relaxation
from neuralsat.settings import DEFAULTS


class GlobalRobustnessTests(unittest.TestCase):
    # Group regression checks for global robustness behavior.
    def setUp(self):
        # Create the fixtures and execution settings used by this group of regression tests.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required; no CPU fallback.')
        self.options = {'device': DEFAULTS.device, 'dtype': getattr(torch, DEFAULTS.dtype)}
        self.settings = replace(DEFAULTS, slope_dtype='float64', slope_iterations=80, intermediate_iterations=0)

    def tensor(self, value):
        # Construct a fixture tensor with the test's explicit device and precision.
        return torch.tensor(value, **self.options)

    def test_symbolic_contract_rejects_invalid_labels_and_shapes(self):
        # Check symbolic contract rejects invalid labels and shapes.
        x, y = ns.Tensor('x', shape=(2, 3)), ns.Tensor('y', shape=(2, 3))
        quantity = ns.GlobalRobustness(x, y, source=0, destination=2)
        self.assertEqual(quantity.operator, 'global_robustness')
        self.assertEqual(quantity.shape, (2,))
        for labels in ((0, 0), (0, 3), (-1, 1), (True, 1)):
            with self.assertRaises(ValueError):
                ns.GlobalRobustness(x, y, source=labels[0], destination=labels[1])
        with self.assertRaises(ValueError):
            ns.GlobalRobustness(x, ns.Tensor('z', shape=(3,)), source=0, destination=1)

    def test_multiclass_minimum_and_empty_destination_regions(self):
        # Check multiclass minimum and empty destination regions.
        source = self.tensor([[[3., 2., 0.], [5., 1., 0.]], [[4., 3., 0.], [2., 1., 0.]]])
        destination = self.tensor([[[0., 0., 1.], [1., 0., 0.]], [[0., 0., 1.], [0., 0., 1.]]])
        left, right = ns.Tensor('left', shape=(2, 3)), ns.Tensor('right', shape=(2, 3))
        quantity = ns.GlobalRobustness(left, right, source=0, destination=2)
        problem = lower_relaxation(quantity, ns.Specification(),
                                  {'left': Bounds(source, source), 'right': Bounds(destination, destination)})
        result = problem.bound(settings=self.settings)
        torch.testing.assert_close(result.upper[1], self.tensor([1., 1.]))
        self.assertEqual(result.upper[0, 0].item(), 1.)
        self.assertGreaterEqual(result.upper[0, 1].item(), 0.)
        self.assertTrue(any(isinstance(node.operator, Minimum) for node in problem.graph.nodes))
        certificate = result.optimized.state.detached()
        certificate.beta[problem.constraints[-1].name][0, 1, 2] = 5.
        warm = problem.bound(settings=self.settings, warm_state=certificate)
        torch.testing.assert_close(warm.upper, self.tensor([[1., 0.], [1., 1.]]))

    def test_abs_coupling_optimizes_without_precomputed_certificate(self):
        # Check abs coupling optimizes without precomputed certificate.
        problem, _ = self.__paired_problem()
        result = problem.bound(settings=self.settings)
        self.assertGreaterEqual(result.upper.item(), 0.25 - DEFAULTS.test_tolerance)
        self.assertLess(result.upper.item(), 0.5)
        history = torch.stack(result.history)
        self.assertTrue((history[1:] <= history[:-1] + DEFAULTS.test_tolerance).all())

    def test_abs_coupling_and_exact_multiclass_dual_certificate(self):
        # Check abs coupling and exact multiclass dual certificate.
        problem, model = self.__paired_problem()
        values, objectives = problem.prepare(self.settings)
        state = initialize(problem.graph, values, 1, self.settings)
        state.beta = {condition.name: self.tensor([[[0.] * condition.rhs.shape[1]]]) for condition in problem.constraints}
        relus = [node for node in problem.graph.nodes if isinstance(node.operator, ReLU)]
        self.assertEqual(len(relus), 2)
        state.slope[relus[0].name].fill_(1.)
        state.slope[relus[1].name].zero_()
        state.slope[problem.output].zero_()
        state.slope[problem.output][..., 0] = 1.
        state.beta[problem.constraints[-2].name].fill_(1.)
        state.beta[problem.constraints[-1].name][..., 1] = 1.
        result = backward(problem.graph, values, objectives, state, problem.constraints)
        torch.testing.assert_close(-result.lower, self.tensor([[0.25]]))
        optimized = problem.bound(settings=self.settings, warm_state=state)
        torch.testing.assert_close(optimized.upper, self.tensor([[0.25]]))
        x, y = self.tensor([[0.25]]), self.tensor([[0.]])
        scores_x, scores_y = model(x), model(y)
        self.assertEqual((scores_x[0, 0] - scores_x[0, 1:]).min().item(), 0.25)
        self.assertEqual((scores_x[0, 0] - scores_x[0, 2]).item(), 0.5)
        self.assertTrue((scores_y[0, 2] >= scores_y[0]).all())
        self.assertLessEqual((x - y).abs().max().item(), 0.25)

    def test_constraint_compiler_does_not_turn_disjunction_into_conjunction(self):
        # Check constraint compiler does not turn disjunction into conjunction.
        x, y = ns.Tensor('x', shape=(3,)), ns.Tensor('y', shape=(3,))
        interval = Bounds(self.tensor([[-1., -1., -1.]]), self.tensor([[1., 1., 1.]]))
        with self.assertRaises(NotImplementedError):
            lower_relaxation(ns.GlobalRobustness(x, y, source=0, destination=1),
                             ns.Specification(ns.Or(x[0] >= 0, x[1] >= 0)), {'x': interval, 'y': interval})

    def test_empty_source_region_has_zero_threshold(self):
        # Check empty source region has zero threshold.
        x, y = ns.Tensor('x', shape=(3,)), ns.Tensor('y', shape=(3,))
        left, right = self.tensor([[0., 2., 1.]]), self.tensor([[0., 0., 1.]])
        problem = lower_relaxation(ns.GlobalRobustness(x, y, source=0, destination=2), ns.Specification(),
                                  {'x': Bounds(left, left), 'y': Bounds(right, right)})
        result = problem.bound(settings=self.settings)
        self.assertEqual(result.upper.item(), 0.)

    def __paired_problem(self):
        # Build a shared-model two-input problem with explicit proximity and class conditions.
        model = torch.nn.Sequential(torch.nn.Linear(1, 3, bias=False)).to(**self.options)
        with torch.no_grad():
            model[0].weight.copy_(self.tensor([[1.], [0.], [-1.]]))
        model.requires_grad_(False)
        network = ns.Network('classifier', inputs={'input': (1, 1)}, outputs={'scores': (1, 3)}, source=model)
        x, y = ns.Tensor('x', shape=(1, 1)), ns.Tensor('y', shape=(1, 1))
        quantity = ns.GlobalRobustness(network(x), network(y), source=0, destination=2)
        background = ns.Specification(ns.In(x, ns.Box(-1, 1)), ns.In(y, ns.Box(-1, 1)),
                                      ns.All(ns.Abs(x - y) <= 0.25))
        interval = Bounds(self.tensor([[[-1.]]]), self.tensor([[[1.]]]))
        return lower_relaxation(quantity, background, {'x': interval, 'y': interval}), model
