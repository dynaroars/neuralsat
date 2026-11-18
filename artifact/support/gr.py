from dataclasses import replace

import torch
import neuralsat as ns
from neuralsat.abstraction import Bounds, BoundState, Constraint, backward, optimize, propagate
from neuralsat.compiler import lower
from neuralsat.settings import DEFAULTS


class GlobalRobustnessCase:
    # Build an analytic directed-margin problem with known bounds and witnesses.
    def __init__(self, threshold=None, *, strict=False):
        # Build the analytic classifier, coupled domains, and class inequalities for threshold tests.
        if not torch.cuda.is_available():
            raise RuntimeError('GR validation requires CUDA; no CPU fallback.')
        self.options = {'device': DEFAULTS.device, 'dtype': getattr(torch, DEFAULTS.dtype)}
        self.model = torch.nn.Sequential(torch.nn.Linear(1, 2, bias=False)).to(**self.options)
        with torch.no_grad():
            self.model[0].weight.copy_(self.tensor([[1.], [-1.]]))
        self.model.requires_grad_(False)
        network = ns.Network('classifier', inputs={'input': (1, 1)}, outputs={'scores': (1, 2)}, source=self.model)
        x, z = ns.Tensor('x', shape=(1, 1)), ns.Tensor('z', shape=(1, 1))
        scores_x, scores_z = network(x), network(z)
        self.margin = scores_x[0, 0] - scores_x[0, 1]
        destination = scores_z[0, 1] - scores_z[0, 0]
        self.background = (self.margin >= 0, destination >= 0,
                           x[0, 0] - z[0, 0] <= 0.25, z[0, 0] - x[0, 0] <= 0.25)
        self.solver = ns.Solver()
        self.solver.add(ns.In(x, ns.Box(-1, 1)), ns.In(z, ns.Box(-1, 1)), *self.background)
        self.violation = None
        if threshold is not None:
            self.violation = self.margin > threshold if strict else self.margin >= threshold
            self.solver.add(self.violation)
        interval = Bounds(self.tensor([[[-1.]]]), self.tensor([[[1.]]]))
        self.compiled = lower(self.solver.specification, {'x': interval, 'z': interval})
        self.values = propagate(self.compiled.graph, self.compiled.inputs)
        self.constraints = tuple(self.__constraint(index, expression) for index, expression in enumerate(self.background))
        self.objective = {self.compiled.expressions[id(self.margin)]: self.tensor([[-1.]])}

    def tensor(self, values):
        # Construct a fixture tensor with the test's explicit device and precision.
        return torch.tensor(values, **self.options)

    def optimize(self):
        # Optimize the analytic GR fixture and retain its bound history.
        settings = replace(DEFAULTS, slope_iterations=120, slope_learning_rate=0.1, learning_rate_decay=0.98)
        return optimize(self.compiled.graph, self.values, self.objective, self.constraints, settings=settings)

    def exact_state(self):
        # -2x + 2z + 2(x - z - 1/4) = -1/2 proves the exact upper bound.
        return BoundState(beta={str(index): self.tensor([[[value]]])
                                for index, value in enumerate((0., 1., 2., 0.))})

    def exact_upper(self):
        # Return the analytic maximum margin for the configured GR fixture.
        return -backward(self.compiled.graph, self.values, self.objective, self.exact_state(), self.constraints).lower

    def violation_lower(self, state):
        # Bound the threshold-violation expression using the analytic fixture's constraints.
        name, _ = self.compiled.predicates[id(self.violation)]
        return backward(self.compiled.graph, self.values, {name: self.tensor([[1.]])}, state, self.constraints).lower

    def witness(self, x, z):
        # Construct a concrete input pair for checking threshold and tie semantics.
        left, right = self.tensor([[x]]), self.tensor([[z]])
        scores_x, scores_z = self.model(left), self.model(right)
        assert ((left >= -1) & (left <= 1) & (right >= -1) & (right <= 1)).all()
        assert (left - right).abs().max() <= 0.25
        assert scores_x[0, 0] >= scores_x[0, 1]
        assert scores_z[0, 1] >= scores_z[0, 0]
        return scores_x[0, 0] - scores_x[0, 1]

    def __constraint(self, index, expression):
        # Build a node inequality for the analytic GR control problem.
        name, _ = self.compiled.predicates[id(expression)]
        return Constraint(str(index), {name: self.tensor([[1.]])}, self.tensor([[0.]]))
