from dataclasses import replace
import torch
import neuralsat as ns
from neuralsat.settings import DEFAULTS
from neuralsat.compiler import lower_relaxation
from neuralsat.compiler.domains.inference import infer
from neuralsat.abstraction.bounding.intervals.propagation import propagate


def fixture(*, dtype='float64', samples=1, **options):
    # Build a small nonlinear directed-robustness problem with a feasible transition at the origin.
    options = dict(dtype=dtype, slope_iterations=15, search_splits=0, sector_iterations=5,
                   quadratic_iterations=5, joint_iterations=60, joint_budget_fraction=1.) | options
    settings = replace(DEFAULTS, **options)
    model = torch.nn.Sequential(torch.nn.Linear(1, 2), torch.nn.ReLU(), torch.nn.Linear(2, 3)).to(
        device=settings.device, dtype=getattr(torch, dtype))
    with torch.no_grad():
        model[0].weight.copy_(model[0].weight.new_tensor([[1.], [-1.]]))
        model[0].bias.zero_()
        model[2].weight.copy_(model[2].weight.new_tensor([[1., -1.], [0., 0.], [0., 0.]]))
        model[2].bias.copy_(model[2].bias.new_tensor([0., 0., -2.]))
    model.requires_grad_(False)
    network = ns.Network('joint', inputs={'input': (samples, 1)}, outputs={'scores': (samples, 3)}, source=model)
    x, y = ns.Tensor('x', shape=(samples, 1)), ns.Tensor('y', shape=(samples, 1))
    left, right = network(x), network(y)
    quantity = ns.GlobalRobustness(left, right, source=0, destination=1)
    solver = ns.Solver(settings=settings)
    solver.add(ns.In(x, ns.Box(-1, 1)), ns.In(y, ns.Box(-1, 1)), ns.All(ns.Abs(x-y) <= .25))
    specification = solver.specification
    inputs = infer(specification, settings)
    problem = lower_relaxation(quantity, specification, inputs, settings=settings)
    return solver, quantity, problem, propagate(problem.graph, inputs), model, settings
