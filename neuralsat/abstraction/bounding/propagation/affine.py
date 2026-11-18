from beartype import beartype
from ....ops.affine import mix as affine_mix
from ..optimization.policy import current


@beartype
def mix(coefficients, lower_slope, upper_slope, lower_bias=None, upper_bias=None, *, axes=()):
    # Select the execution-scoped affine kernel without coupling operators to a hardware backend.
    return affine_mix(coefficients, lower_slope, upper_slope, lower_bias, upper_bias,
                      axes=axes, implementation=current().affine_mix_implementation)
