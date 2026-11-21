from functools import singledispatch
from beartype import beartype
import torch
from ...constraints.affine.splits import SplitConstraint


@singledispatch
def extract(constraint):
    # Ignore constraints without a registered implication for binary activation phases.
    return {}


@extract.register(SplitConstraint)
def __splits(constraint):
    # Accumulate explicit phase implications while preserving contradictory zero-boundary histories.
    tensors = constraint.tensors
    sign, point = tensors['sign'], tensors['point']
    result = {}
    for identifier, name in zip(constraint.identifiers, constraint.nodes, strict=True):
        occupied = (tensors['node'] == identifier) & (sign != 0)
        coordinate = torch.where(occupied, tensors['coordinate'], 0)
        width = torch.Size(constraint.shapes[name]).numel()
        shape = (sign.shape[0], width)
        negative = occupied & (sign > 0) & (point <= 0)
        positive = occupied & (sign < 0) & (point >= 0)
        inactive = torch.zeros(shape, device=sign.device, dtype=torch.uint8).scatter_reduce_(1, coordinate, negative.to(torch.uint8), reduce='amax')
        active = torch.zeros_like(inactive).scatter_reduce_(1, coordinate, positive.to(torch.uint8), reduce='amax')
        result[name] = inactive+2*active
    return result


@beartype
def collect(constraints):
    # Combine independent phase implications without assigning inconsistent boundary histories.
    result = {}
    for constraint in constraints:
        for name, value in extract(constraint).items():
            result[name] = result.get(name, torch.zeros_like(value)) | value
    return result
