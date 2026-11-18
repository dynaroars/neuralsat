from ...bounding.propagation.signs import split
from collections import OrderedDict
from math import prod
import torch
from beartype import beartype
from ..base import Operator
from ...bounding.intervals.bounds import Bounds
from ...bounding.problems.exponential.expression import ExpPolynomial
from ...bounding.problems.exponential.relaxation import Relaxation
from ....settings import Settings


@beartype
class ExponentialBranches(Operator):
    # Bound fused exponential-polynomial branches with shared relaxation parameters.
    def __init__(self, expression: ExpPolynomial, shape: tuple[int, ...], basis: torch.Tensor,
                 scale: torch.Tensor, settings: Settings):
        # Bind branch expressions, coordinate bases, scales, and relaxation settings.
        self.expression, self.shape, self.basis, self.scale = expression, shape, basis, scale
        self.settings = settings
        self.__bounds = None
        self.__versions = None
        self.__cache: OrderedDict[tuple[int, int], Relaxation] = OrderedDict()

    def forward(self, coordinates: torch.Tensor) -> torch.Tensor:
        # Evaluate the fused exponential-polynomial branches at concrete coordinates.
        shape = coordinates.shape
        if tuple(shape[1:-1]) != self.shape or shape[-1] != self.basis.shape[0]:
            raise ValueError('Fused coordinates do not match the declared shape.')
        variables = coordinates.reshape(shape[0], -1, shape[-1]).to(self.basis)@self.basis
        values = self.expression.evaluate(variables)
        return values.reshape(shape[0], *self.shape, values.shape[-1]).to(coordinates)

    def refinement_inputs(self, parents: tuple[str, ...]) -> tuple[str, ...]:
        # Identify parent nodes whose intervals should be tightened before relaxing this operator.
        return parents

    def project_slope(self, slope: torch.Tensor) -> None:
        # Project trainable relaxation parameters back into this operator's admissible domain.
        return

    def initialize_slope(self, inputs: tuple[Bounds, ...], rows: int) -> torch.Tensor:
        # Allocate the operator's relaxation parameters for every subproblem and objective row.
        value = inputs[0]
        pieces = [relaxation.initial for _, _, relaxation in self.__chunks(value)]
        data = torch.cat(pieces).reshape(value.lower.shape[0], *self.shape, *pieces[0].shape[1:])
        return data[:, None].expand(-1, rows, *data.shape[1:]).clone()

    def interval(self, value: Bounds) -> Bounds:
        # Enclose fused exponential branches over the supplied input intervals.
        low, high = [], []
        for _, _, relaxation in self.__chunks(value):
            left, right = relaxation.interval()
            low.append(left)
            high.append(right)
        shape = (value.lower.shape[0], *self.shape, low[0].shape[-1])
        return Bounds(torch.cat(low).reshape(shape).to(value.lower), torch.cat(high).reshape(shape).to(value.upper))

    def backward(self, wedge: torch.Tensor, inputs: tuple[Bounds, ...], slope: torch.Tensor | None):
        # Propagate objective coefficients through fused exponential branches and accumulate the affine intercept.
        value = inputs[0]
        batch, rows, dimension = wedge.shape[0], wedge.shape[1], value.lower.shape[-1]
        members = prod(self.shape)
        weights = wedge.movedim(1, -2).reshape(batch*members, rows, wedge.shape[-1])
        parameters = None
        if slope is not None:
            parameters = slope.movedim(1, -3).reshape(batch*members, rows, *slope.shape[-2:])
        result = wedge.new_zeros(batch*members, rows, dimension)
        intercept = wedge.new_zeros(batch*members, rows)
        for start, stop, relaxation in self.__chunks(value):
            for first in range(0, rows, self.settings.fused_objective_chunk):
                last = min(rows, first+self.settings.fused_objective_chunk)
                active = weights[start:stop, first:last]
                if not active.any():
                    continue
                state = relaxation.initial[:, None].expand(-1, last-first, -1, -1)
                if parameters is not None:
                    state = parameters[start:stop, first:last].to(state)
                low, low_bias, high, high_bias = relaxation.planes(state)
                positive, negative = split(active)
                positive, negative = positive.to(low), negative.to(low)
                result[start:stop, first:last] = ((positive[..., None]*low+negative[..., None]*high).sum(-2)).to(result)
                intercept[start:stop, first:last] = ((positive*low_bias+negative*high_bias).sum(-1)).to(intercept)
        parent = result.reshape(batch, *self.shape, rows, dimension).movedim(-2, 1)
        return (parent,), intercept.reshape(batch, members, rows).sum(1)

    def __chunks(self, value: Bounds):
        # Partition feature objectives into bounded-size chunks for fused relaxation work.
        if tuple(value.lower.shape[1:-1]) != self.shape or value.lower.shape[-1] != self.basis.shape[0]:
            raise ValueError('Fused expression inputs do not match their declared feature dimensions.')
        versions = None if value.lower.is_inference() or value.upper.is_inference() else (value.lower._version, value.upper._version)
        if versions is None or self.__bounds is None or self.__bounds[0] is not value.lower or self.__bounds[1] is not value.upper or versions != self.__versions:
            self.__bounds, self.__versions = (value.lower, value.upper), versions
            self.__cache.clear()
        count = value.lower.shape[0]*prod(self.shape)
        for start in range(0, count, self.settings.fused_feature_chunk):
            stop = min(count, start+self.settings.fused_feature_chunk)
            yield start, stop, self.__prepare(value, start, stop)

    def __prepare(self, value: Bounds, start: int, stop: int) -> Relaxation:
        # Build or reuse a fused relaxation for the current input interval and parameter state.
        key = (start, stop)
        if key in self.__cache:
            self.__cache.move_to_end(key)
            return self.__cache[key]
        with torch.no_grad():
            lower = value.lower.flatten(0, -2)[start:stop].to(dtype=getattr(torch, self.settings.fused_dtype))
            upper = value.upper.flatten(0, -2)[start:stop].to(lower)
            indices = torch.arange(start, stop, device=lower.device) % prod(self.shape)
            relaxation = Relaxation.build(self.expression.select(indices), lower, upper,
                                           self.basis, self.scale[indices], self.settings)
        self.__cache[key] = relaxation
        while len(self.__cache) > self.settings.fused_cache_entries:
            self.__cache.popitem(last=False)
        return relaxation
