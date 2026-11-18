from beartype import beartype
import torch


@beartype
def center_radius(lower, upper):
    # Preserve small endpoint sums and avoid overflow when finite endpoints require half-scaled arithmetic.
    center, radius = (lower+upper)*.5, (upper-lower)*.5
    half_lower, half_upper = lower*.5, upper*.5
    return (torch.where(torch.isfinite(center), center, half_lower+half_upper),
            torch.where(torch.isfinite(radius), radius, half_upper-half_lower))


@beartype
def terms(coefficients, lower, upper):
    # Preserve stored endpoint products while selecting the midpoint coefficient subgradient at zero.
    return __EndpointProduct.apply(coefficients, lower, upper)


@beartype
class __EndpointProduct(torch.autograd.Function):
    # Separate exact endpoint selection from the chosen subgradient at the coefficient kink.
    @staticmethod
    def forward(ctx, coefficients, lower, upper):
        # Store broadcast operands and evaluate the original endpoint products without midpoint rounding.
        ctx.save_for_backward(coefficients, lower, upper)
        return coefficients.clamp(min=0)*lower+coefficients.clamp(max=0)*upper

    @staticmethod
    def backward(ctx, gradient):
        # Return analytic endpoint derivatives and a midpoint coefficient derivative with broadcast reductions.
        coefficients, lower, upper = ctx.saved_tensors
        coefficient_gradient = lower_gradient = upper_gradient = None
        if ctx.needs_input_grad[0]:
            center, _ = center_radius(lower, upper)
            selected = torch.where(coefficients > 0, lower, torch.where(coefficients < 0, upper, center))
            coefficient_gradient = (gradient*selected).sum_to_size(coefficients.shape).to(coefficients)
        if ctx.needs_input_grad[1]:
            lower_gradient = (gradient*coefficients.clamp(min=0)).sum_to_size(lower.shape).to(lower)
        if ctx.needs_input_grad[2]:
            upper_gradient = (gradient*coefficients.clamp(max=0)).sum_to_size(upper.shape).to(upper)
        return coefficient_gradient, lower_gradient, upper_gradient


@beartype
def minimum(coefficients, lower, upper):
    # Reduce batched box support with matrix products and the same midpoint subgradient at zero.
    dtype = torch.promote_types(coefficients.dtype, lower.dtype)
    weights = coefficients.unsqueeze(-1).flatten(2).to(dtype)
    center, radius = center_radius(lower, upper)
    center = center.unsqueeze(-1).flatten(1).to(dtype).unsqueeze(-1)
    radius = radius.unsqueeze(-1).flatten(1).to(dtype).unsqueeze(-1)
    return (torch.bmm(weights, center)-torch.bmm(weights.abs(), radius)).squeeze(-1)
