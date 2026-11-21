from dataclasses import replace
from itertools import combinations
import unittest
import torch
from neuralsat.abstraction import Bounds, from_sequential, propagate
from neuralsat.abstraction.bounding.clipping.prepare import prepare
from neuralsat.abstraction.constraints.affine.splits import SplitConstraint
from neuralsat.abstraction.representation.state.cache import BoundCache
from neuralsat.settings import DEFAULTS


class QuadraticClippingTests(unittest.TestCase):
    # Check the same input box and opposite phase histories with and without quadratic support.
    def test_tighter_bounds_enclose_both_exact_phase_extrema(self):
        # Compare a two-dimensional affine/ReLU prefix against every vertex of its linear regions.
        device = DEFAULTS.device
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(0)
            model = torch.nn.Sequential(torch.nn.Linear(2, 3), torch.nn.ReLU(), torch.nn.Linear(3, 2),
                                        torch.nn.ReLU()).to(device=device, dtype=torch.float64)
        graph = from_sequential(model.requires_grad_(False))
        template = torch.ones((2, 2), device=device, dtype=torch.float64)
        inputs = {'input': Bounds(-template, template)}
        signs = template.new_tensor([[-1.], [1.]])
        locations = torch.zeros_like(signs, dtype=torch.long)
        split = SplitConstraint(('0',), {'0': torch.Size((3,))},
                                {'node': locations, 'coordinate': locations, 'point': signs*0, 'sign': signs})
        settings = replace(DEFAULTS, clipping='complete', clipping_intermediate=True, clipping_inputs=False)
        observed = []
        for enabled in (False, True):
            cache = BoundCache()
            values = propagate(graph, inputs)
            values['0'].lower[0, 0].clamp_(min=0)
            values['0'].upper[1, 0].clamp_(max=0)
            cache.retain_intervals(values)
            returned, _ = prepare(graph, inputs, cache, replace(settings, clipping_quadratic=enabled), (split,))
            self.assertIs(returned, inputs)
            observed.append(Bounds(cache.tensors['lower', '2'], cache.tensors['upper', '2']))
        plain, quadratic = observed
        self.assertTrue(bool((quadratic.lower >= plain.lower).all()))
        self.assertTrue(bool((quadratic.upper <= plain.upper).all()))
        self.assertGreater(float(quadratic.lower[0, 1]-plain.lower[0, 1]), 0.05)
        exact = self.__extrema(model, template, signs)
        tolerance = settings.test_tolerance
        self.assertTrue(bool((quadratic.lower <= exact.lower+tolerance).all()))
        self.assertTrue(bool((quadratic.upper >= exact.upper-tolerance).all()))

    def __extrema(self, model, prototype, signs):
        # Enumerate box walls and ReLU zero lines, then assign vertices to the matching split rows.
        identity = torch.eye(2, device=prototype.device, dtype=prototype.dtype)
        normals = torch.cat((identity, identity, model[0].weight))
        offsets = torch.cat((prototype[0], -prototype[0], -model[0].bias))
        pairs = torch.tensor(list(combinations(range(len(normals)), 2)), device=prototype.device)
        matrices = normals[pairs]
        valid = torch.linalg.det(matrices).abs() > DEFAULTS.test_tolerance
        points = torch.linalg.solve(matrices[valid], offsets[pairs[valid], None]).squeeze(-1)
        points = points[(points.abs() <= 1+DEFAULTS.test_tolerance).all(1)]
        preactivation = model[0](points)
        outputs = model[2](preactivation.relu())
        feasible = (signs*preactivation[:, 0] <= DEFAULTS.test_tolerance)[..., None]
        return Bounds(torch.where(feasible, outputs, torch.inf).amin(1),
                      torch.where(feasible, outputs, -torch.inf).amax(1))
