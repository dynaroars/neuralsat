from beartype import beartype
import torch


@beartype
def mix(coefficients, lower_slope, upper_slope, lower_bias, upper_bias, axes):
    # Select the positive plane at zero coefficients and preserve eager PyTorch broadcasting and gradients.
    positive = coefficients >= 0
    lower = torch.where(positive, coefficients, 0.)
    upper = torch.where(positive, 0., coefficients)
    output = lower*lower_slope+upper*upper_slope
    if lower_bias is None and upper_bias is None:
        return output, output.new_zeros(tuple(size for axis, size in enumerate(output.shape) if axis not in axes))
    bias = output.new_zeros(())
    if lower_bias is not None:
        bias = lower*lower_bias
    if upper_bias is not None:
        bias = bias+upper*upper_bias
    output, bias = torch.broadcast_tensors(output, bias)
    bias = bias.sum(axes) if len(axes) else bias
    return output, bias
