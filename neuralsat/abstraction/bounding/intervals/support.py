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
def coefficient_endpoints(coefficients: torch.Tensor, lower: torch.Tensor, upper: torch.Tensor) -> torch.Tensor:
    # Select the appropriate endpoint away from zero and the midpoint subgradient at zero.
    center, _ = center_radius(lower, upper)
    return torch.where(coefficients > 0, lower, torch.where(coefficients < 0, upper, center))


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
            selected = coefficient_endpoints(coefficients, lower, upper)
            coefficient_gradient = (gradient*selected).sum_to_size(coefficients.shape).to(coefficients)
        if ctx.needs_input_grad[1]:
            lower_gradient = (gradient*coefficients.clamp(min=0)).sum_to_size(lower.shape).to(lower)
        if ctx.needs_input_grad[2]:
            upper_gradient = (gradient*coefficients.clamp(max=0)).sum_to_size(upper.shape).to(upper)
        return coefficient_gradient, lower_gradient, upper_gradient


@beartype
def minimum(coefficients: torch.Tensor, lower: torch.Tensor, upper: torch.Tensor) -> torch.Tensor:
    # Reduce batched box support with matrix products and the same midpoint subgradient at zero.
    dtype = torch.promote_types(coefficients.dtype, lower.dtype)
    weights = coefficients.unsqueeze(-1).flatten(2).to(dtype)
    lower = lower.unsqueeze(-1).flatten(1).to(dtype)
    upper = upper.unsqueeze(-1).flatten(1).to(dtype)
    return __EndpointMinimum.apply(weights, lower, upper)


@beartype
class __EndpointMinimum(torch.autograd.Function):
    # Evaluate box support from stored endpoints while preserving the optimizer's midpoint subgradient.
    @staticmethod
    def forward(ctx, weights: torch.Tensor, lower: torch.Tensor, upper: torch.Tensor) -> torch.Tensor:
        # Sum signed endpoint products with batched matrix multiplication without center-radius cancellation.
        result = (torch.bmm(weights.clamp(min=0), lower.unsqueeze(-1))
                  +torch.bmm(weights.clamp(max=0), upper.unsqueeze(-1))).squeeze(-1)
        valid = torch.isfinite(result)
        ctx.save_for_backward(weights, lower, upper, valid)
        # Overflow supplies no finite lower certificate even when later cancellation would have made the exact sum finite.
        return torch.where(valid, result, -torch.inf)

    @staticmethod
    def backward(ctx, gradient: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        # Differentiate endpoint products and choose the interval midpoint only for zero coefficients.
        weights, lower, upper, valid = ctx.saved_tensors
        gradient = torch.where(valid, gradient, 0.)
        weight_gradient = lower_gradient = upper_gradient = None
        if ctx.needs_input_grad[0]:
            selected = coefficient_endpoints(weights, lower[:, None], upper[:, None])
            weight_gradient = gradient.unsqueeze(-1)*selected
        if any(ctx.needs_input_grad[1:]):
            weights = torch.where(valid.unsqueeze(-1), weights, 0.)
        if ctx.needs_input_grad[1]:
            lower_gradient = torch.bmm(weights.clamp(min=0).transpose(1, 2), gradient.unsqueeze(-1)).squeeze(-1)
        if ctx.needs_input_grad[2]:
            upper_gradient = torch.bmm(weights.clamp(max=0).transpose(1, 2), gradient.unsqueeze(-1)).squeeze(-1)
        return weight_gradient, lower_gradient, upper_gradient
