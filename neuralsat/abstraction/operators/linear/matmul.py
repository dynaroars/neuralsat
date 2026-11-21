from ..arithmetic.multiply import Multiply
from beartype import beartype
import torch
from ...bounding.intervals.bounds import Bounds
from ....settings import DEFAULTS


@beartype
class MatMul(Multiply):
    # Relax matrix multiplication when both operands may vary.
    def interval(self, left: Bounds, right: Bounds) -> Bounds:
        # Promote vectors without including the verification batch in matrix dimensions.
        x, y = self.__matrices(left, right)
        product = super().interval(Bounds.from_validated(x.lower[..., :, :, None], x.upper[..., :, :, None]),
                                   Bounds.from_validated(y.lower[..., None, :, :], y.upper[..., None, :, :]))
        lower, upper = product.lower.sum(-2), product.upper.sum(-2)
        if right.lower.ndim == 2:
            lower, upper = lower.squeeze(-1), upper.squeeze(-1)
        if left.lower.ndim == 2:
            axis = -1 if right.lower.ndim == 2 else -2
            lower, upper = lower.squeeze(axis), upper.squeeze(axis)
        return Bounds(lower, upper)

    def initialize_slope(self, inputs: tuple[Bounds, ...], rows: int) -> torch.Tensor | None:
        # Allocate bilinear relaxation parameters after vector promotion and feature broadcasting.
        left, right = self.__matrices(*inputs)
        shape = torch.broadcast_shapes(left.lower.shape[:-2], right.lower.shape[:-2])
        shape += (left.lower.shape[-2], left.lower.shape[-1], right.lower.shape[-1])
        return left.lower.new_full((shape[0], rows, *shape[1:]), DEFAULTS.slope_initial)

    def backward(self, wedge: torch.Tensor, inputs: tuple[Bounds, ...], slope: torch.Tensor | None) -> tuple[tuple[torch.Tensor | None, ...], torch.Tensor]:
        # Propagate promoted matrix objectives and restore each original operand's coefficient shape.
        left, right = self.__matrices(*inputs)
        if inputs[1].lower.ndim == 2:
            wedge = wedge.unsqueeze(-1)
        if inputs[0].lower.ndim == 2:
            wedge = wedge.unsqueeze(-2)
        x = Bounds.from_validated(left.lower[..., :, :, None], left.upper[..., :, :, None])
        y = Bounds.from_validated(right.lower[..., None, :, :], right.upper[..., None, :, :])
        product_wedge = wedge.unsqueeze(-2).expand(*wedge.shape[:-1], left.lower.shape[-1], wedge.shape[-1])
        parents, bias = super().backward(product_wedge, (x, y), slope)
        return tuple(parent.reshape(original.lower.shape[0], wedge.shape[1], *original.lower.shape[1:])
                     for parent, original in zip(parents, inputs, strict=True)), bias

    def __matrices(self, left: Bounds, right: Bounds) -> tuple[Bounds, Bounds]:
        # Align feature ranks while retaining equal leading verification batches.
        if min(left.lower.ndim, right.lower.ndim) < 2 or left.lower.shape[0] != right.lower.shape[0]:
            raise ValueError('MatMul requires non-scalar operands with equal verification batches.')
        shapes = [value.lower.shape for value in (left, right)]
        if len(shapes[0]) == 2:
            shapes[0] = (shapes[0][0], 1, shapes[0][1])
        if len(shapes[1]) == 2:
            shapes[1] = (*shapes[1], 1)
        rank = max(map(len, shapes))
        shapes = [(shape[0], *((1,)*(rank-len(shape))), *shape[1:]) for shape in shapes]
        if shapes[0][-1] != shapes[1][-2]:
            raise ValueError('MatMul inner dimensions must agree.')
        torch.broadcast_shapes(shapes[0][1:-2], shapes[1][1:-2])
        return tuple(Bounds.from_validated(value.lower.reshape(shape), value.upper.reshape(shape))
                     for value, shape in zip((left, right), shapes, strict=True))
