from dataclasses import replace
from time import monotonic
from unittest.mock import patch
import unittest
import torch
from neuralsat.settings import DEFAULTS
from neuralsat.common.budget import Budget
from neuralsat.abstraction import Bounds, from_sequential, propagate, backward, optimize
from neuralsat.abstraction.bounding.providers import FixedBounds
from neuralsat.abstraction.bounding.optimization.parameters import initialize
from neuralsat.abstraction.bounding.optimization import engine as optimization_engine
from artifact.support.observed_method import ObservedMethod


class OptimizationScheduleTests(unittest.TestCase):
    # Preserve evaluated certificates and selected initialization across stops and deadlines.
    def setUp(self):
        # Build an unstable CUDA rectifier whose lower slope improves with each Adam update.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required.')
        self.settings = replace(DEFAULTS, slope_iterations=4, branch_iterations=3, optimize_intermediate=False)
        self.graph = from_sequential(torch.nn.Sequential(torch.nn.ReLU()).cuda())
        lower = torch.full((1, 1), -1., device='cuda', dtype=torch.float64)
        self.inputs = {'input': Bounds(lower, lower+3)}
        self.values = propagate(self.graph, self.inputs)
        self.objective = {'0': torch.ones(1, 1, 1, device='cuda', dtype=torch.float64)}
        self.steps = self.evaluations = 0
        self.expire_budget = None

    def __step(self, original, optimizer, *args, **kwargs):
        # Observe real Adam updates and optionally expire the shared budget immediately afterward.
        result = original(optimizer, *args, **kwargs)
        self.steps += 1
        if self.expire_budget is not None:
            self.expire_budget.deadline = monotonic()
        return result

    def __evaluate(self, original, provider):
        # Count actual provider evaluations without replacing their returned intervals.
        self.evaluations += 1
        return original(provider)

    def __stop(self, lower):
        # Stop when the first improved lower certificate exceeds the selected test threshold.
        return bool((lower > -.95).all())

    def __optimize(self, **options):
        # Instrument real bound evaluations and updates while leaving all numerical implementations intact.
        with patch.object(torch.optim.Adam, 'step', ObservedMethod(torch.optim.Adam.step, self.__step)), \
             patch.object(FixedBounds, 'evaluate', ObservedMethod(FixedBounds.evaluate, self.__evaluate)), \
             patch.object(optimization_engine, 'backward', wraps=backward) as calls:
            result = optimize(self.graph, self.values, self.objective, settings=self.settings, **options)
        return result, calls.call_count

    def __check_certificate(self, result):
        # Reconstruct retained affine coefficients and replay the matching retained relaxation state.
        reconstructed = result.result.intercept+self.inputs['input'].minimum(result.result.input_wedges['input'])
        torch.testing.assert_close(reconstructed, result.result.lower)
        torch.testing.assert_close(backward(self.graph, self.values, self.objective, result.state).lower, result.result.lower)
        for previous, current in zip(result.history, result.history[1:]):
            self.assertTrue(bool((current >= previous).all()))

    def test_final_evaluation_has_no_update(self):
        # Execute four evaluations and three updates after the separately retained baseline.
        result, calls = self.__optimize()
        self.assertEqual((self.evaluations, self.steps, calls), (4, 3, 5))
        self.assertEqual(len(result.history), 4)
        self.__check_certificate(result)

    def test_warm_child_uses_child_evaluation_limit(self):
        # Preserve warm and fresh baselines before three child evaluations and two updates.
        parent = optimize(self.graph, self.values, self.objective, settings=self.settings)
        result, calls = self.__optimize(warm_state=parent.state)
        self.assertEqual((self.evaluations, self.steps, calls), (3, 2, 5))
        self.assertTrue(bool((result.result.lower >= parent.result.lower).all()))
        self.__check_certificate(result)

    def test_stop_retains_current_evaluation_before_update(self):
        # Return the first satisfying certificate without performing another Adam step.
        result, calls = self.__optimize(stop=self.__stop)
        self.assertEqual((self.evaluations, self.steps, calls), (2, 1, 3))
        self.assertTrue(self.__stop(result.result.lower))
        self.__check_certificate(result)

    def test_deadline_never_returns_unevaluated_state(self):
        # Discard a parameter update when its resulting bound cannot be evaluated before the deadline.
        self.expire_budget = Budget(None)
        result, calls = self.__optimize(budget=self.expire_budget)
        self.assertEqual((self.evaluations, self.steps, calls), (1, 1, 2))
        torch.testing.assert_close(result.result.lower, self.inputs['input'].lower)
        self.__check_certificate(result)

    def test_zero_evaluations_keeps_baseline(self):
        # Return the initial valid certificate without updating any relaxation parameter.
        self.settings = replace(self.settings, slope_iterations=0)
        result, calls = self.__optimize()
        self.assertEqual((self.steps, calls), (0, 1))
        self.__check_certificate(result)

    def __record_slope(self, graph, bounds, objectives, state, *args, **kwargs):
        # Snapshot each evaluated parameter before later Adam updates mutate its storage.
        self.slopes.append({name: value.detach().clone() for name, value in state.slope.items()})
        return backward(graph, bounds, objectives, state, *args, **kwargs)

    def test_fresh_certificate_does_not_replace_warm_optimization_start(self):
        # Retain a stronger fresh certificate while following the restored parent slope's optimization path.
        self.settings = replace(self.settings, optimization_start='warm')
        self.__check_start(0)

    def test_optional_best_start_selects_stronger_fresh_parameters(self):
        # Improve the optimizer's starting bound by selecting fresh parameters when the inherited ones are weaker.
        self.settings = replace(self.settings, optimization_start='best')
        self.__check_start(1)

    def __check_start(self, selected):
        # Compare the actual first optimization evaluation with the requested warm or fresh baseline.
        lower = torch.full((1, 1), -2., device='cuda', dtype=torch.float64)
        self.inputs = {'input': Bounds(lower, lower+3)}
        self.values = propagate(self.graph, self.inputs)
        warm = initialize(self.graph, self.values, 1, self.settings)
        for value in warm.slope.values():
            value.fill_(1.)
        self.slopes = []
        with patch.object(optimization_engine, 'backward', side_effect=self.__record_slope):
            result = optimize(self.graph, self.values, self.objective, settings=self.settings, warm_state=warm)
        torch.testing.assert_close(self.slopes[0]['0'], torch.ones_like(self.slopes[0]['0']))
        torch.testing.assert_close(self.slopes[1]['0'], torch.zeros_like(self.slopes[1]['0']))
        torch.testing.assert_close(self.slopes[2]['0'], self.slopes[selected]['0'])
        torch.testing.assert_close(result.result.lower, torch.zeros_like(result.result.lower))
        torch.testing.assert_close(result.state.slope['0'], self.slopes[1]['0'])
        self.__check_certificate(result)
