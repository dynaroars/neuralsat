from ..arithmetic.multiply import Multiply
from beartype import beartype
import torch
from ...bounding.intervals.bounds import Bounds
from ....settings import DEFAULTS


@beartype
class MatMul(Multiply):
    # Relax matrix multiplication when both operands may vary.
    def interval(self, left: Bounds, right: Bounds) -> Bounds:
        # Enclose matrix multiplication over the supplied input intervals.
        product = super().interval(Bounds(left.lower[..., :, :, None], left.upper[..., :, :, None]),
                                   Bounds(right.lower[..., None, :, :], right.upper[..., None, :, :]))
        return Bounds(product.lower.sum(-2), product.upper.sum(-2))

    def initialize_slope(self, inputs: tuple[Bounds, ...], rows: int) -> torch.Tensor | None:
        # Allocate the operator's relaxation parameters for every subproblem and objective row.
        shape = torch.broadcast_shapes(inputs[0].lower.shape[:-2], inputs[1].lower.shape[:-2])
        shape += (inputs[0].lower.shape[-2], inputs[0].lower.shape[-1], inputs[1].lower.shape[-1])
        return inputs[0].lower.new_full((shape[0], rows, *shape[1:]), DEFAULTS.slope_initial)

    def backward(self, wedge: torch.Tensor, inputs: tuple[Bounds, ...], slope: torch.Tensor | None) -> tuple[tuple[torch.Tensor | None, ...], torch.Tensor]:
        # Propagate objective coefficients through matrix multiplication and accumulate the affine intercept.
        left, right = inputs
        x = Bounds(left.lower[..., :, :, None], left.upper[..., :, :, None])
        y = Bounds(right.lower[..., None, :, :], right.upper[..., None, :, :])
        product_wedge = wedge.unsqueeze(-2).expand(*wedge.shape[:-1], left.lower.shape[-1], wedge.shape[-1])
        parents, bias = super().backward(product_wedge, (x, y), slope)
        return (parents[0].squeeze(-1), parents[1].squeeze(-3)), bias
