from dataclasses import replace
import unittest
import torch
from neuralsat.settings import DEFAULTS
from neuralsat.abstraction import Bounds, from_sequential
from neuralsat.abstraction.bounding.intervals.propagation import propagate
from neuralsat.abstraction.bounding.optimization.parameters import initialize
from neuralsat.abstraction.bounding.propagation.crown import backward
from neuralsat.abstraction.representation.state.cache import BoundCache
from neuralsat.abstraction.operators.activation.relu import ReLU
from neuralsat.abstraction.operators.activation.prelu import PReLU
from neuralsat.abstraction.operators.batch import BatchLift
from neuralsat.abstraction.constraints.affine.phase_slopes import negative_slope
from neuralsat.abstraction.constraints.affine.phase_relation import PhaseRelation
from neuralsat.abstraction.constraints.affine.splits import constraints
from neuralsat.abstraction.constraints.affine.support import used


class PhaseRelationTests(unittest.TestCase):
    # Validate exact phase equations and complete decision support under frozen root relaxations.
    def setUp(self):
        # Allocate phase fixtures on the production CUDA device.
        self.options = {'device': DEFAULTS.device, 'dtype': getattr(torch, DEFAULTS.dtype)}
        self.settings = replace(DEFAULTS, split_constraint_strategy='affine_phase')

    def history(self, batch, width, sign):
        # Assign one history slot to every flattened neuron coordinate.
        return {'node': torch.zeros(batch, width, device=DEFAULTS.device, dtype=torch.long),
                'coordinate': torch.arange(width, device=DEFAULTS.device).expand(batch, -1),
                'point': torch.zeros(batch, width, **self.options),
                'sign': torch.full((batch, width), sign, **self.options)}

    def test_registered_phase_equalities(self):
        # Match both exact activation phases for channel slopes and lifted model samples.
        operators = ((ReLU(), (2, 3)), (PReLU(torch.tensor([.2, .4], **self.options)), (2, 2, 3)),
                     (BatchLift(PReLU(torch.tensor([.2, .4], **self.options))), (2, 3, 2, 2)))
        for operator, shape in operators:
            for sign in (-1., 1.):
                with self.subTest(operator=type(operator).__name__, sign=sign):
                    point = torch.linspace(.1, 1., torch.Size(shape).numel(), **self.options).reshape(shape)*(-sign)
                    negative = negative_slope(operator, point)
                    history = self.history(shape[0], point[0].numel(), sign)
                    relation = PhaseRelation('x', 'y', 0, history, negative)
                    count = relation.rhs.shape[1]
                    multiplier = torch.eye(count, **self.options)[None].expand(shape[0], -1, -1)
                    terms, bias = relation.terms(multiplier)
                    output = operator.interval(Bounds(point, point)).lower
                    result = bias+(terms['x']*point[:, None]).flatten(2).sum(-1)+(terms['y']*output[:, None]).flatten(2).sum(-1)
                    torch.testing.assert_close(result, torch.zeros_like(result))
                    self.assertEqual(relation.history_slots.shape, (shape[0], 2*point[0].numel()))

    def test_phase_relation_improves_frozen_triangle(self):
        # Recover the exact .5 lower bound for .5-ReLU(x) under x<=0 without clamping intervals.
        model = torch.nn.Sequential(torch.nn.ReLU(), torch.nn.Linear(1, 1)).to(**self.options)
        with torch.no_grad():
            model[1].weight.fill_(-1.)
            model[1].bias.fill_(.5)
        graph = from_sequential(model)
        inputs = {'input': Bounds(-torch.ones(1, 1, **self.options), torch.ones(1, 1, **self.options))}
        values = propagate(graph, inputs)
        cache = BoundCache()
        cache.retain_intervals(values)
        cache.tensors.update({('split', name): value for name, value in self.history(1, 1, 1.).items()})
        shared = cache.resources
        ordinary = constraints(graph, inputs, cache, replace(self.settings, split_constraint_strategy='sign'))
        self.assertEqual(len(ordinary), 1)
        relations = constraints(graph, inputs, cache, self.settings)
        self.assertEqual(len(relations), 2)
        self.assertNotIn('split_support', shared)
        objective = {graph.nodes[-1].name: torch.ones(1, 1, 1, **self.options)}
        state = initialize(graph, values, 1, self.settings)
        state.beta[ordinary[0].name] = torch.full((1, 1, 1), .5, **self.options)
        triangle = backward(graph, values, objective, state, ordinary)
        torch.testing.assert_close(triangle.lower, torch.zeros(1, 1, **self.options))
        state.beta[relations[0].name].zero_()
        state.beta[relations[1].name] = torch.tensor([[[1., 0.]]], **self.options)
        exact = backward(graph, values, objective, state, relations)
        torch.testing.assert_close(exact.lower, torch.full((1, 1), .5, **self.options))
        cache.tensors['beta', ('fresh',), relations[0].name] = state.beta[relations[0].name]
        cache.tensors['beta', ('fresh',), relations[1].name] = state.beta[relations[1].name]
        self.assertTrue(used(cache, {('fresh',)}).all())
        self.assertFalse(used(cache, {('other',)}).any())
        cache.tensors['beta', ('fresh',), relations[1].name] = state.beta[relations[1].name].flip(-1)
        self.assertTrue(used(cache, {('fresh',)}).all())
        cache.tensors['beta', ('fresh',), relations[1].name].zero_()
        self.assertFalse(used(cache, {('fresh',)}).any())

    def test_unused_activation_relations_are_omitted(self):
        # Avoid adding zero equality rows for activations absent from the current history.
        graph = from_sequential(torch.nn.Sequential(torch.nn.ReLU(), torch.nn.ReLU()))
        inputs = {'input': Bounds(-torch.ones(1, 1, **self.options), torch.ones(1, 1, **self.options))}
        cache = BoundCache()
        cache.retain_intervals(propagate(graph, inputs))
        cache.tensors.update({('split', name): value for name, value in self.history(1, 1, 1.).items()})
        result = constraints(graph, inputs, cache, self.settings)
        self.assertEqual([constraint.name for constraint in result], ['__activation_splits', '__activation_phase/0'])

    def test_crossing_threshold_does_not_imply_phase(self):
        # Exclude a split whose nonzero threshold still allows both activation pieces.
        reference = torch.zeros(1, 2, **self.options)
        history = self.history(1, 2, 1.)
        history['point'][0, 0] = .5
        history['point'][0, 1] = -.5
        relation = PhaseRelation('x', 'y', 0, history, negative_slope(ReLU(), reference))
        self.assertEqual(relation.history_slots.tolist(), [[-1, -1, 1, 1]])
