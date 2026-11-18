from beartype import beartype
from ..common.registry import Registry
from ..settings import DEFAULTS


implementations = Registry('affine sign mixing')


@implementations.register('eager')
@beartype
def eager(coefficients, lower_slope, upper_slope, lower_bias, upper_bias, axes):
    # Evaluate the portable tensor implementation with ordinary automatic differentiation.
    from .torch.affine_eager import mix
    return mix(coefficients, lower_slope, upper_slope, lower_bias, upper_bias, axes)


@implementations.register('scripted')
@beartype
def scripted(coefficients, lower_slope, upper_slope, lower_bias, upper_bias, axes):
    # Load the scripted PyTorch implementation only when explicitly selected.
    from .torch.affine_autograd import mix
    return mix(coefficients, lower_slope, upper_slope, lower_bias, upper_bias, axes)


@beartype
def mix(coefficients, lower_slope, upper_slope, lower_bias=None, upper_bias=None, *, axes=(), implementation=DEFAULTS.affine_mix_implementation):
    # Combine signed affine planes and reduce intercept axes through the selected registered backend.
    rank = max(value.ndim for value in (coefficients, lower_slope, upper_slope, lower_bias, upper_bias) if value is not None)
    if tuple(sorted(set(axes))) != axes or any(axis < 0 or axis >= rank for axis in axes):
        raise ValueError('Intercept reduction axes must be sorted, unique and within the broadcast result rank.')
    return implementations.resolve(implementation)(coefficients, lower_slope, upper_slope, lower_bias, upper_bias, axes)
