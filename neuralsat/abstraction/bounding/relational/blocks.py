from functools import singledispatch
import torch
from ...operators import Linear, Conv2d, ConvTranspose2d, Affine, Add, Sum, Scale, Constant, ReLU, ElementwiseAffine, Flatten
from ...operators.batch import BatchLift
from ..intervals.propagation import propagate
from ...representation.wedges.dispatch import propagate as push


@singledispatch
def role(operator):
    # Identify an operator's supported role in incremental-sector decomposition.
    raise NotImplementedError(f'No incremental-sector definition for {type(operator).__name__}.')


def __affine(operator):
    # Classify this operator as affine for sector-block decomposition.
    return 'affine'


for _operator in (Linear, Conv2d, ConvTranspose2d, Affine, Add, Sum, Scale, Constant, ElementwiseAffine, Flatten):
    role.register(_operator)(__affine)


@role.register(ReLU)
def __relu(operator):
    # Identify a ReLU as an activation frontier for sector decomposition.
    return 'relu'


@role.register(BatchLift)
def __lift(operator):
    # Delegate paired-operator classification through the verification-batch wrapper.
    return role(operator.operator)


def blocks(graph, inputs, output, coefficient):
    # Express preactivations and output objectives in terms of inputs and earlier activation outputs.
    roles = {node.name: role(node.operator) for node in graph.nodes}
    values = propagate(graph, inputs)
    # Express each preactivation in terms of inputs and earlier activation outputs.
    frontier, matrices = list(graph.inputs), []
    for node in graph.nodes:
        if roles[node.name] != 'relu':
            continue
        parent = node.parents[0]
        reference = values[parent].lower
        width = reference[0].numel()
        identity = torch.eye(width, device=reference.device, dtype=reference.dtype).reshape(1, width, *reference.shape[1:])
        matrices.append(affine(graph, values, {parent: identity}, frontier)[0][0])
        frontier.append(node.name)
    rows = coefficient.chunks(values[output].lower) if hasattr(coefficient, "chunks") else (coefficient,)
    objective = torch.cat([affine(graph, values, {output: row}, frontier)[0][0] for row in rows])
    return tuple(matrices), objective


def affine(graph, values, objectives, frontier):
    # Backpropagate affine coefficients until they reach the current frontier.
    pending = dict(objectives)
    prototype = next(iter(objectives.values()))
    intercept = prototype.new_zeros(prototype.shape[:2])
    for node in reversed(graph.nodes):
        if node.name not in pending or node.name in frontier:
            continue
        wedge = pending.pop(node.name)
        # Retain affine offsets for standard constraints as well as paired differences.
        parents, bias = push(wedge, node.operator, tuple(values[name] for name in node.parents), None)
        intercept = intercept + bias
        for name, value in zip(node.parents, parents, strict=True):
            if value is not None:
                pending[name] = pending.get(name, 0) + value
    terms = []
    for name in frontier:
        shape = values[name].lower.shape[1:]
        value = pending.get(name, prototype.new_zeros(*prototype.shape[:2], *shape))
        terms.append(value.flatten(2))
    return torch.cat(terms, -1), intercept
