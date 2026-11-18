from ...bounding.propagation.signs import split
from beartype import beartype
import torch
from ..base import Operator
from ...bounding.intervals.bounds import Bounds
from ....settings import DEFAULTS


@beartype
def probability_bounds(lower: torch.Tensor, upper: torch.Tensor):
    # Enclose softmax probabilities using the shared denominator relation.
    width = lower.shape[-1]
    shape = lower.shape
    low, high = lower.reshape(-1, width), upper.reshape(-1, width)
    mask = torch.eye(width, device=lower.device, dtype=torch.bool)
    lower_logs, upper_logs = [], []
    for start in range(0, low.shape[0], DEFAULTS.softmax_group_chunk):
        a, b = low[start:start+DEFAULTS.softmax_group_chunk], high[start:start+DEFAULTS.softmax_group_chunk]
        lower_logs.append(-torch.logsumexp((b[:, None, :]-a[:, :, None]).masked_fill(mask, 0), -1))
        upper_logs.append(-torch.logsumexp((a[:, None, :]-b[:, :, None]).masked_fill(mask, 0), -1))
    log_lower, log_upper = torch.cat(lower_logs).reshape(shape), torch.cat(upper_logs).reshape(shape)
    return log_lower.exp(), log_upper.exp(), log_lower, log_upper


@beartype
class Softmax(Operator):
    # Relax normalized probabilities while preserving their shared denominator structure.
    def __init__(self, axis: int = -1):
        # Select the feature axis whose entries share the softmax normalization.
        self.axis = axis

    def interval(self, value: Bounds) -> Bounds:
        # Enclose softmax over the supplied input intervals.
        lower, upper, _, _ = probability_bounds(value.lower.movedim(self.axis, -1), value.upper.movedim(self.axis, -1))
        return Bounds(lower.movedim(-1, self.axis), upper.movedim(-1, self.axis))

    def refinement_inputs(self, parents: tuple[str, ...]) -> tuple[str, ...]:
        # Identify parent nodes whose intervals should be tightened before relaxing this operator.
        return parents

    def initialize_slope(self, inputs: tuple[Bounds, ...], rows: int) -> torch.Tensor | None:
        # Allocate the operator's relaxation parameters for every subproblem and objective row.
        shape = inputs[0].lower.shape
        return inputs[0].lower.new_full((shape[0], rows, *shape[1:]), DEFAULTS.slope_initial)

    def backward(self, wedge: torch.Tensor, inputs: tuple[Bounds, ...], slope: torch.Tensor | None) -> tuple[tuple[torch.Tensor | None, ...], torch.Tensor]:
        # Propagate objective coefficients through softmax and accumulate the affine intercept.
        axis = self.axis % inputs[0].lower.ndim
        if axis == 0:
            raise ValueError('Softmax cannot mix verification subproblems.')
        lower = inputs[0].lower.movedim(axis, -1)[:, None]
        upper = inputs[0].upper.movedim(axis, -1)[:, None]
        weight = wedge.movedim(axis+1, -1)
        location = DEFAULTS.slope_initial if slope is None else slope.movedim(axis+1, -1).clamp(0, 1)
        point = lower+location*(upper-lower)
        shift = upper.amax(-1, keepdim=True)
        lo, hi, center = lower-shift, upper-shift, point-shift
        span = upper-lower
        slope = hi.exp()*(-torch.expm1(-span))/torch.where(span > 0, span, 1.)
        slope = torch.where(span > 0, slope, hi.exp())
        offset = lo.exp()-slope*lo
        denominator = (slope*center+offset).sum(-1, keepdim=True)
        diagonal = center.exp()/denominator
        rank = diagonal/denominator
        lower_bias = diagonal-diagonal*point+rank*(slope*point).sum(-1, keepdim=True)
        pl, pu, logl, logu = probability_bounds(lower, upper)
        logwidth = logu-logl
        upper_slope = (pu-pl)/torch.where(logwidth > 0, logwidth, 1.)
        upper_slope = torch.where(logwidth > 0, upper_slope, 0.)
        upper_offset = pu-upper_slope*logu
        probabilities = point.softmax(-1)
        upper_value = upper_offset+upper_slope*(point-torch.logsumexp(point, -1, keepdim=True))
        upper_bias = upper_value-upper_slope*point+upper_slope*(probabilities*point).sum(-1, keepdim=True)
        positive, negative = split(weight)
        result = positive*diagonal-(positive*rank).sum(-1, keepdim=True)*slope
        result = result+negative*upper_slope-(negative*upper_slope).sum(-1, keepdim=True)*probabilities
        intercept = (positive*lower_bias+negative*upper_bias).unsqueeze(-1).flatten(2).sum(-1)
        return (result.movedim(-1, axis+1),), intercept
