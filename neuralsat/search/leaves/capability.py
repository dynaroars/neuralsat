from functools import singledispatch
from beartype import beartype
import torch
from ...abstraction.bounding.intervals.bounds import Bounds
from ...abstraction.operators import Affine, Constant, Add, ElementwiseAffine, Scale, Sum, Linear, Differences, Conv2d, ConvTranspose2d, BatchNorm, Flatten
from ...abstraction.operators.arithmetic.difference import Difference
from ...abstraction.operators.batch import BatchLift
from ...abstraction.operators.linear.matrix import MatrixAffine
from ...abstraction.operators.activation import ReLU, PReLU


@singledispatch
def affine(operator, inputs):
    # Reject operators without a registered exact affine representation on the current region.
    return torch.zeros(inputs[0].lower.shape[0], device=inputs[0].lower.device, dtype=torch.bool)


@beartype
def __linear(operator, inputs):
    # Accept operators whose backward transformation is an exact affine identity.
    return torch.ones(inputs[0].lower.shape[0], device=inputs[0].lower.device, dtype=torch.bool)


for _operator in (MatrixAffine, Affine, Constant, Add, ElementwiseAffine, Scale, Sum, Linear, Differences,
                  Conv2d, ConvTranspose2d, BatchNorm, Flatten, Difference):
    affine.register(_operator)(__linear)


@affine.register(ReLU)
@affine.register(PReLU)
def __rectifier(operator, inputs):
    # Accept a rectifier only when every coordinate has a fixed activation phase.
    value = inputs[0]
    return ~((value.lower < 0) & (value.upper > 0)).flatten(1).any(1)


@affine.register(BatchLift)
def __lift(operator, inputs):
    # Check all model samples independently before combining each verification domain's capability.
    batch, samples = inputs[0].lower.shape[:2]
    merged = tuple(Bounds(value.lower.flatten(0, 1), value.upper.flatten(0, 1)) for value in inputs)
    return affine(operator.operator, merged).reshape(batch, samples).all(1)


@beartype
def supported(graph, values):
    # Require every graph node to have exact affine semantics on each candidate leaf.
    first = next(iter(values.values())).lower
    result = torch.ones(first.shape[0], device=first.device, dtype=torch.bool)
    for node in graph.nodes:
        result &= affine(node.operator, tuple(values[name] for name in node.parents) or (values[node.name],))
    return result
