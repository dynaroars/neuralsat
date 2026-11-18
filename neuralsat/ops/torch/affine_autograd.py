from beartype import beartype
import torch
from . import affine_kernels


@beartype
def mix(coefficients, lower_slope, upper_slope, lower_bias, upper_bias, axes):
    # Apply scripted tensor kernels while retaining only original operands for differentiation.
    return __AffineMix.apply(coefficients, lower_slope, upper_slope, lower_bias, upper_bias, axes)


@beartype
class __AffineMix(torch.autograd.Function):
    # Define the portable PyTorch autograd contract for sign-dependent affine propagation.
    @staticmethod
    def forward(ctx, coefficients, lower_slope, upper_slope, lower_bias, upper_bias, axes):
        # Save original operands and evaluate the scripted forward without recording eager intermediates.
        ctx.save_for_backward(coefficients, lower_slope, upper_slope, lower_bias, upper_bias)
        ctx.axes = list(axes)
        ctx.set_materialize_grads(False)
        result = affine_kernels.forward(coefficients, lower_slope, upper_slope, lower_bias, upper_bias, ctx.axes)
        ctx.shape = list(result[0].shape)
        inactive = []
        if not any(ctx.needs_input_grad[:3]):
            inactive.append(result[0])
        if (lower_bias is None and upper_bias is None) or not any(ctx.needs_input_grad[index] for index in (0, 3, 4)):
            inactive.append(result[1])
        ctx.mark_non_differentiable(*inactive)
        return result

    @staticmethod
    def backward(ctx, output_gradient, bias_gradient):
        # Compute only requested gradients and restore each original operand's broadcast shape and dtype.
        result = affine_kernels.backward(*ctx.saved_tensors, output_gradient, bias_gradient,
                                         ctx.axes, ctx.shape, list(ctx.needs_input_grad[:5]))
        return (*result, None)
