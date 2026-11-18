from typing import Optional, List, Tuple
import torch
from torch import Tensor


@torch.jit.script
def forward(coefficients: Tensor, lower_slope: Tensor, upper_slope: Tensor,
            lower_bias: Optional[Tensor], upper_bias: Optional[Tensor], axes: List[int]) -> Tuple[Tensor, Tensor]:
    # Evaluate affine planes with clamped signs and reduce optional intercept contributions.
    positive, negative = coefficients.clamp(min=0), coefficients.clamp(max=0)
    output = positive*lower_slope+negative*upper_slope
    shape = torch.jit.annotate(List[int], [])
    for axis, size in enumerate(output.shape):
        if axis not in axes:
            shape.append(size)
    if lower_bias is None and upper_bias is None:
        return output, output.new_zeros(shape)
    bias = output.new_zeros(())
    if lower_bias is not None:
        bias = positive*lower_bias
    if upper_bias is not None:
        bias = bias+negative*upper_bias
    output, bias = torch.broadcast_tensors(output, bias)
    bias = bias.sum(axes) if len(axes) else bias
    return output, bias


@torch.jit.script
def __reduce(gradient: Tensor, operand: Tensor) -> Tensor:
    # Restore each operand's original broadcast shape and gradient dtype.
    return gradient.sum_to_size(operand.shape).to(operand)


@torch.jit.script
def backward(coefficients: Tensor, lower_slope: Tensor, upper_slope: Tensor,
             lower_bias: Optional[Tensor], upper_bias: Optional[Tensor],
             output_gradient: Optional[Tensor], bias_gradient: Optional[Tensor],
             axes: List[int], shape: List[int], needed: List[bool]) -> Tuple[Optional[Tensor], Optional[Tensor], Optional[Tensor], Optional[Tensor], Optional[Tensor]]:
    # Differentiate signed affine planes with a positive-only zero branch and exact broadcast reductions.
    positive = coefficients >= 0
    grad_coefficient = torch.jit.annotate(Optional[Tensor], None)
    grad_lower = torch.jit.annotate(Optional[Tensor], None)
    grad_upper = torch.jit.annotate(Optional[Tensor], None)
    grad_lower_bias = torch.jit.annotate(Optional[Tensor], None)
    grad_upper_bias = torch.jit.annotate(Optional[Tensor], None)
    expanded_bias = bias_gradient
    if expanded_bias is not None:
        for axis in axes:
            expanded_bias = expanded_bias.unsqueeze(axis)
        expanded_bias = expanded_bias.expand(shape)
    if needed[0]:
        combined = torch.zeros_like(coefficients)
        if output_gradient is not None:
            combined = combined+output_gradient*torch.where(positive, lower_slope, upper_slope)
        if expanded_bias is not None and lower_bias is not None:
            combined = combined+expanded_bias*torch.where(positive, lower_bias, 0.)
        if expanded_bias is not None and upper_bias is not None:
            combined = combined+expanded_bias*torch.where(positive, 0., upper_bias)
        grad_coefficient = __reduce(combined, coefficients)
    if needed[1] and output_gradient is not None:
        grad_lower = __reduce(output_gradient*torch.where(positive, coefficients, 0.), lower_slope)
    if needed[2] and output_gradient is not None:
        grad_upper = __reduce(output_gradient*torch.where(positive, 0., coefficients), upper_slope)
    if needed[3] and expanded_bias is not None and lower_bias is not None:
        grad_lower_bias = __reduce(expanded_bias*torch.where(positive, coefficients, 0.), lower_bias)
    if needed[4] and expanded_bias is not None and upper_bias is not None:
        grad_upper_bias = __reduce(expanded_bias*torch.where(positive, 0., coefficients), upper_bias)
    return grad_coefficient, grad_lower, grad_upper, grad_lower_bias, grad_upper_bias
