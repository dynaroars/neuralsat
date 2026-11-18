from dataclasses import replace
import torch
from neuralsat.abstraction.bounding.intervals.bounds import Bounds
from neuralsat.abstraction.representation.graph.structure import Graph, Node
from neuralsat.abstraction.operators import Linear, ReLU, Add
from neuralsat.abstraction.constraints.quadratic.graph import extract
from neuralsat.abstraction.constraints.quadratic.geometry import PairedGeometry
from neuralsat.abstraction.constraints.quadratic.objective import Objective
from neuralsat.abstraction.constraints.quadratic.problem import QuadraticProblem
from neuralsat.settings import DEFAULTS


def problem():
    # Build a biased residual graph with two independent quadratic objectives for algebra checks.
    options = {'device': DEFAULTS.device, 'dtype': torch.float64}
    a = torch.tensor([[1., -0.4], [0.3, 0.8]], **options)
    b = torch.tensor([[0.7, -0.2], [-0.1, 0.9]], **options)
    bias = torch.tensor([0.2, -0.1], **options)
    output = torch.tensor([[1., -0.2], [-0.1, 1.], [-0.3, -0.4]], **options)
    graph = Graph(('x',), (Node('z1', Linear(a, bias), ('x',)), Node('a1', ReLU(), ('z1',)),
                           Node('branch', Linear(b, -bias), ('a1',)), Node('z2', Add(), ('branch', 'x')),
                           Node('a2', ReLU(), ('z2',)), Node('out', Linear(output, output.new_tensor([0.1, -0.2, 0.3])), ('a2',))))
    lower, upper = a.new_full((1, 2), -1), a.new_full((1, 2), 1)
    cut = extract(graph, {'x': Bounds(lower, upper)}, 'out', 2)
    w, c = cut.output, cut.offset
    source = torch.stack((w[0]-w[[1, 2]], w[2]-w[[0, 1]]))
    destination = torch.stack((w[1]-w[[0, 2]], w[1]-w[[0, 2]]))
    source_bias = torch.stack((c[0]-c[[1, 2]], c[2]-c[[0, 1]]))
    destination_bias = torch.stack((c[1]-c[[0, 2]], c[1]-c[[0, 2]]))
    objective = Objective(source, destination, source_bias, destination_bias,
                          a.new_tensor([[1., 0.], [0., 1.]]), a.new_tensor([[1., 0.], [0., 1.]]))
    geometry = PairedGeometry.build(cut, a.new_full((1, 2), 0.3))
    settings = replace(DEFAULTS, quadratic_iterations=10)
    return QuadraticProblem(geometry, objective, (lower[0], lower[0]), (upper[0], upper[0]),
                            a.new_ones(2), None, settings)


def dense_form(diagonal, cross, linear):
    # Assemble a small dense Hessian independently from the production block support calculation.
    widths = [value.shape[-1] for value in linear]
    matrix = linear[0].new_zeros(linear[0].shape[0], sum(widths), sum(widths))
    start = widths[0]
    for index, width in enumerate(widths[1:], 1):
        matrix[:, start:start+width, start:start+width] = diagonal[index]
        matrix[:, start:start+width, :start] = cross[index]
        matrix[:, :start, start:start+width] = cross[index].transpose(-1, -2)
        start += width
    return matrix, torch.cat(linear, -1)


def direct_terms(problem, coordinates):
    # Evaluate each original equality and inequality directly at arbitrary frontier coordinates.
    geometry, state = problem.geometry, problem.state
    left, right = [], []
    for t, m, r, d in zip(coordinates, geometry.middle, geometry.radius, geometry.distance, strict=True):
        u, v = t.chunk(2, -1)
        left.append(m+r*u+d*v/2)
        right.append(m+r*u-d*v/2)
    x, y = torch.cat(left, -1), torch.cat(right, -1)
    obj = problem.objective
    value = (state.source*(torch.einsum('qkn,qn->qk', obj.source, x)+obj.source_bias)).sum(-1)
    value += (state.destination*(torch.einsum('qkn,qn->qk', obj.destination, y)+obj.destination_bias)).sum(-1)
    for i, (w, b) in enumerate(zip(geometry.graph.weights, geometry.graph.biases, strict=True)):
        z = torch.stack((torch.cat(left[:i+1], -1) @ w.T+b, torch.cat(right[:i+1], -1) @ w.T+b), 1)
        a = torch.stack((left[i+1], right[i+1]), 1)
        radius, distance = geometry.radius[i+1], geometry.distance[i+1]
        r = torch.where(radius > 0, radius, 1.)
        d = torch.where(distance > 0, distance, 1.)
        value += (state.equality[i]/r.square()*a*(z-a)).sum((1, 2))
        delta, pre_delta = a[:, 0]-a[:, 1], z[:, 0]-z[:, 1]
        value += (state.difference[i]/d.square()*delta*(pre_delta-delta)).sum(-1)
        pre = geometry.graph.preactivation[i]
        lo, hi = pre.lower[0], pre.upper[0]
        crossing = (lo < 0) & (hi > 0)
        slope = torch.where(crossing, hi/torch.where(crossing, hi-lo, 1.), (lo >= 0).to(lo))
        intercept = torch.where(crossing, -lo*slope, 0.)
        rows = torch.stack((a, a-z, slope*z+intercept-a), 1)
        value += (state.linear[i]/r*rows).sum((1, 2, 3))
    lx, ux, ly, uy = state.inputs.unbind(1)
    value += (lx*(left[0]-problem.lower[0])+ux*(problem.upper[0]-left[0])
              +ly*(right[0]-problem.lower[1])+uy*(problem.upper[1]-right[0])).sum(-1)
    return value
