from dataclasses import dataclass
from beartype import beartype
import torch
from ...intervals.bounds import Bounds
from ...intervals.support import center_radius
from ....constraints.quadratic.graph import CutGraph


@beartype
@dataclass(frozen=True)
class Forms:
    # Store normalized affine objectives and the ReLU equalities and inequalities used in the dual.
    objective: torch.Tensor
    objective_offset: torch.Tensor
    equality_quadratic: torch.Tensor
    equality_linear: torch.Tensor
    equality_offset: torch.Tensor
    inequality_linear: torch.Tensor
    inequality_offset: torch.Tensor


@beartype
def build(cut: CutGraph, boxes: tuple[Bounds, ...], preactivation: tuple[Bounds, ...],
          positions: torch.Tensor, halfspaces: tuple[torch.Tensor, torch.Tensor]) -> Forms:
    # Express the graph over normalized box variables and assemble ReLU complementarity terms.
    lower, upper = (torch.cat([getattr(box, side).flatten(1) for box in boxes], -1)
                    for side in ('lower', 'upper'))
    center, radius = center_radius(lower, upper)
    width = center.shape[-1]
    identity = torch.eye(width, device=center.device, dtype=center.dtype)
    quadratic, equality, equal_offset, inequality, unequal_offset = [], [], [], [], []
    start = boxes[0].lower.shape[-1]
    for weight, bias, box in zip(cut.weights, cut.biases, preactivation, strict=True):
        end = start+weight.shape[0]
        a = identity[start:end]*radius[:, None]
        a0 = center[:, start:end]
        z = torch.nn.functional.pad(weight, (0, width-start))*radius[:, None]
        z0 = center[:, :start] @ weight.T+bias
        difference, offset = a-z, a0-z0
        # Expand the exact product a(a-z) in the normalized box coordinates.
        quadratic.append(a[..., :, None]*difference[..., None, :])
        equality.append(a*offset[..., None]+difference*a0[..., None])
        equal_offset.append(a0*offset)
        lo, hi = box.lower.flatten(1), box.upper.flatten(1)
        crossing = (lo < 0) & (hi > 0)
        slope = torch.where(crossing, hi/torch.where(crossing, hi-lo, 1.), (lo >= 0).to(lo))
        intercept = torch.where(crossing, -lo*slope, 0.)
        inequality.extend((difference, slope[..., None]*z-a, z, -z))
        unequal_offset.extend((offset, slope*z0+intercept-a0, z0-lo, hi-z0))
        start = end
    matrix, bias = halfspaces
    input_width = matrix.shape[-1]
    inequality.append(torch.nn.functional.pad(-matrix*radius[:, None, :input_width], (0, width-input_width)))
    unequal_offset.append(-bias-(matrix*center[:, None, :input_width]).sum(-1))
    output = cut.output[positions]
    objective = output*radius[:, None]
    offset = (output*center[:, None]).sum(-1)+cut.offset[positions]
    return Forms(objective, offset, torch.cat(quadratic, 1), torch.cat(equality, 1),
                 torch.cat(equal_offset, 1), torch.cat(inequality, 1), torch.cat(unequal_offset, 1))
