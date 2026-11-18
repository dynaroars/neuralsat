from beartype import beartype
import torch
from .geometry import gather, materialize, masked
from ....bounding.intervals.support import terms as support_terms


@beartype
class PatchWedge:
    # Store objective coefficients in local spatial rectangles with explicit global origins.
    def __init__(self, coefficients: torch.Tensor, origins: torch.Tensor, feature_shape: tuple[int, ...]):
        # Validate local geometry while preserving differentiable coefficient values.
        if len(feature_shape) < 3 or coefficients.ndim != len(feature_shape)+2:
            raise ValueError('Spatial patches require channel and two spatial feature axes.')
        if tuple(coefficients.shape[2:-2]) != feature_shape[:-2] or origins.shape != (*coefficients.shape[:2], 2):
            raise ValueError('Patch channels, batch axes, and spatial origins must agree.')
        if origins.device != coefficients.device or origins.dtype != torch.long:
            raise ValueError('Patch origins require device-aligned integer coordinates.')
        self.coefficients, self.origins, self.feature_shape = coefficients, origins, feature_shape

    @property
    def shape(self):
        # Expose the full objective shape without allocating its dense coefficient matrix.
        return (*self.coefficients.shape[:2], *self.feature_shape)

    def new_zeros(self, shape):
        # Allocate intercepts with the coefficient tensor's dtype and execution device.
        return self.coefficients.new_zeros(shape)

    def dense(self):
        # Materialize exact global coefficients for operators without a local patch rule.
        return materialize(self)

    def minimum(self, bounds):
        # Minimize local affine coefficients over gathered input intervals.
        coefficients = masked(self.coefficients, self.origins, self.feature_shape)
        terms = support_terms(coefficients, gather(bounds.lower, self), gather(bounds.upper, self))
        return terms.flatten(2).sum(-1)

    def __add__(self, other):
        # Preserve aligned rectangles and use exact dense addition for different receptive fields.
        if isinstance(other, int) and other == 0:
            return self
        if isinstance(other, PatchWedge):
            if self.shape != other.shape:
                raise ValueError('Wedge shapes must agree for addition.')
            if self.coefficients.shape == other.coefficients.shape and torch.equal(self.origins, other.origins):
                return PatchWedge(self.coefficients+other.coefficients, self.origins, self.feature_shape)
        from ..state import dense
        return self.dense()+dense(other)

    __radd__ = __add__
