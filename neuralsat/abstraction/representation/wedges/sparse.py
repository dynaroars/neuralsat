from ...bounding.propagation.affine import mix
from beartype import beartype
import torch
from ....settings import DEFAULTS
from ...bounding.intervals.support import terms as support_terms


@beartype
class SparseWedge:
    # Store affine coefficients sparsely across subproblems and objective rows.
    def __init__(self, tensor: torch.Tensor, feature_shape: tuple[int, ...]):
        # Coalesce sparse coefficient entries and retain their original feature layout.
        self.tensor = tensor.coalesce()
        self.feature_shape = feature_shape

    @classmethod
    def from_dense(cls, value: torch.Tensor):
        # Convert a dense coefficient tensor into sparse wedge storage.
        return cls(value.unsqueeze(-1).flatten(2).to_sparse(), tuple(value.shape[2:]))

    @property
    def shape(self):
        # Return the represented tensor dimensions without materializing its values.
        return (*self.tensor.shape[:2], *self.feature_shape)

    def new_zeros(self, shape):
        # Allocate a zero tensor matching the coefficient representation's device and dtype.
        return self.tensor.values().new_zeros(shape)

    def dense(self):
        # Materialize coefficient values in the dense tensor representation.
        return self.tensor.to_dense().reshape(self.shape)

    def __add__(self, other):
        # Combine compatible sparse coefficients without losing their feature layout.
        if isinstance(other, int) and other == 0:
            return self
        if isinstance(other, torch.Tensor):
            other = SparseWedge.from_dense(other)
        if not isinstance(other, SparseWedge):
            from .state import dense
            return self.dense()+dense(other)
        if self.shape != other.shape:
            raise ValueError('Wedge shapes must agree for addition.')
        return SparseWedge(self.tensor + other.tensor, self.feature_shape)

    __radd__ = __add__

    def minimum(self, bounds):
        # Minimize sparse affine coefficients over their input intervals.
        batch, row, feature = self.tensor.indices()
        values = self.tensor.values()
        lower, upper = bounds.lower.unsqueeze(-1).flatten(1), bounds.upper.unsqueeze(-1).flatten(1)
        terms = support_terms(values, lower[batch, feature], upper[batch, feature])
        return self.reduce(terms)

    def reduce(self, values):
        # Sum the sparse coefficient contributions over feature coordinates.
        batch, row, _ = self.tensor.indices()
        output = values.new_zeros(self.tensor.shape[0]*self.tensor.shape[1])
        return output.scatter_add(0, batch*self.tensor.shape[1]+row, values).reshape(self.tensor.shape[:2])

    def relu(self, bounds, slope):
        # Propagate sparse coefficients through ReLU slopes and accumulate the intercept.
        batch, row, feature = self.tensor.indices()
        values = self.tensor.values()
        lower, upper = bounds.lower.unsqueeze(-1).flatten(1)[batch, feature], bounds.upper.unsqueeze(-1).flatten(1)[batch, feature]
        unstable = (lower < 0) & (upper > 0)
        chord = torch.where(unstable, upper/torch.where(unstable, upper-lower, 1.), (lower >= 0).to(values.dtype))
        slope = (upper > -lower).to(values.dtype) if slope is None else slope.unsqueeze(-1).flatten(2)[batch, row, feature].clamp(0, 1)
        slope = torch.where(unstable, slope, (lower >= 0).to(values.dtype))
        intercept = torch.where(unstable, -lower*chord, 0.)
        output, bias = mix(values, slope, chord, upper_bias=intercept)
        tensor = torch.sparse_coo_tensor(self.tensor.indices(), output, self.tensor.shape, is_coalesced=True)
        return SparseWedge(tensor, self.feature_shape), self.reduce(bias)

    def convolution(self, operator, bounds):
        # Map sparse convolution coefficients back through the input patch geometry.
        from .convolution import prefer_dense
        if prefer_dense(self, operator, bounds):
            parents, bias = operator.backward(self.dense(), (bounds,), None)
            return parents[0], bias
        from .convolution_geometry import topology
        geometry = topology(self, operator, bounds)
        values = self.tensor.values()
        terms = values[geometry.source_entries]*operator.weight.flatten()[geometry.weight_entries]
        coefficients = values.new_zeros(geometry.positions.shape[1]).scatter_add(0, geometry.reduction, terms)
        shape = (*self.tensor.shape[:2], bounds.lower[0].numel())
        tensor = torch.sparse_coo_tensor(geometry.positions, coefficients, shape, is_coalesced=True)
        bias = torch.zeros_like(operator.weight[:, 0, 0, 0]) if operator.bias is None else operator.bias
        return SparseWedge(tensor, tuple(bounds.lower.shape[1:])), self.reduce(values*bias[geometry.output_channels])

    def unary(self, curve, bounds, slope):
        # Propagate sparse coefficients through elementwise affine relaxation planes.
        batch, row, feature = self.tensor.indices()
        values = self.tensor.values()
        lower = bounds.lower.reshape(bounds.lower.shape[0], -1)[batch, feature]
        upper = bounds.upper.reshape(bounds.upper.shape[0], -1)[batch, feature]
        position = DEFAULTS.slope_initial if slope is None else slope.reshape(*slope.shape[:2], -1)[batch, row, feature].clamp(0, 1)
        lk, lb, uk, ub = curve.planes(lower, upper, position)
        coefficients, bias = mix(values, lk, uk, lb, ub)
        tensor = torch.sparse_coo_tensor(self.tensor.indices(), coefficients, self.tensor.shape, is_coalesced=True)
        return SparseWedge(tensor, self.feature_shape), self.reduce(bias)
