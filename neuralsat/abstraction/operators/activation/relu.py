from ...bounding.propagation.affine import mix
from ...representation.wedges.sparse import SparseWedge
from beartype import beartype
import torch
from ..base import Operator
from ...bounding.intervals.bounds import Bounds


@beartype
class ReLU(Operator):
    # Propagate exact stable regions and affine relaxations of unstable ReLUs.
    def interval(self, value: Bounds) -> Bounds:
        # Enclose ReLU over the supplied input intervals.
        return Bounds(value.lower.relu(), value.upper.relu())

    def initialize_slope(self, inputs: tuple[Bounds, ...], rows: int) -> torch.Tensor | None:
        # Allocate the operator's relaxation parameters for every subproblem and objective row.
        lower, upper = inputs[0].lower, inputs[0].upper
        slope = (upper > -lower).to(lower.dtype)
        return slope[:, None].expand(-1, rows, *slope.shape[1:]).clone()

    def refinement_inputs(self, parents: tuple[str, ...]) -> tuple[str, ...]:
        # Identify parent nodes whose intervals should be tightened before relaxing this operator.
        return parents

    def branch_inputs(self, parents: tuple[str, ...]) -> tuple[str, ...]:
        # Expose the preactivation as the domain partition for this piecewise-linear operator.
        return parents

    def branch_scores(self, value, wedges, bias, mask=None):
        # Compute reference bias/intercept scores and backup intercept scores for unstable coordinates.
        lower, upper = value.lower, value.upper
        unstable = (lower < 0) & (upper > 0)
        chord = upper/torch.where(unstable, upper-lower, 1.)
        intercept = -lower*chord
        ratio = torch.cat(wedges, dim=1) if wedges else lower.new_zeros(lower.shape[0], 1, *lower.shape[1:])
        active = torch.ones(ratio.shape[:2], device=ratio.device, dtype=torch.bool) if mask is None else mask
        weights = active.reshape(*active.shape, *((1,)*(ratio.ndim-2)))
        count = active.sum(1).clamp(min=1).reshape(lower.shape[0], *((1,)*(lower.ndim-1)))
        negative = ratio.clamp(max=0)*intercept[:, None]
        biased = ratio*bias[:, None]
        primary = (torch.maximum(biased*(chord[:, None]-1), biased*chord[:, None])+negative).abs()
        score = (primary*weights).sum(1)/count
        backup = -(negative*weights).sum(1)/count
        return (torch.where(unstable, score, -torch.inf), torch.where(unstable, backup, -torch.inf)), torch.zeros_like(lower)

    def backward(self, wedge: torch.Tensor, inputs: tuple[Bounds, ...], slope: torch.Tensor | None) -> tuple[tuple[torch.Tensor | None, ...], torch.Tensor]:
        # Propagate objective coefficients through ReLU and accumulate the affine intercept.
        lower, upper = inputs[0].lower[:, None], inputs[0].upper[:, None]
        unstable = (lower < 0) & (upper > 0)
        denominator = torch.where(unstable, upper - lower, torch.ones_like(lower))
        chord = torch.where(unstable, upper / denominator, (lower >= 0).to(lower.dtype))
        slope = self.initialize_slope(inputs, wedge.shape[1]) if slope is None else slope.clamp(0, 1)
        slope = torch.where(unstable, slope, (lower >= 0).to(lower.dtype))
        bias = torch.where(unstable, -lower * chord, torch.zeros_like(lower))
        output, intercept = mix(wedge, slope, chord, upper_bias=bias, axes=tuple(range(2, wedge.ndim)))
        return (output,), intercept

    def sparse_backward(self, wedge: SparseWedge, inputs: tuple[Bounds, ...], slope: torch.Tensor | None) -> tuple[tuple[torch.Tensor | SparseWedge | None, ...], torch.Tensor]:
        # Propagate sparse output coefficients using the operator's supported sparse rule.
        result, bias = wedge.relu(inputs[0], slope)
        return (result,), bias
