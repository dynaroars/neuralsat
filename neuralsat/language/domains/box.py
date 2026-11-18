from beartype import beartype
from dataclasses import dataclass
from fractions import Fraction

from ..core.expression import Expression, constant
from ..tensor.reductions import All
from ..tensor.data import constant_elements
from ..tensor.shape import broadcast


@beartype
@dataclass(frozen=True, slots=True, eq=False, init=False)
class Box:
    # Represent exact lower and upper limits for symbolic membership constraints.
    lower: Expression
    upper: Expression
    shape: tuple[int, ...]

    def __init__(self, lower: object, upper: object) -> None:
        # Convert explicit box endpoints to immutable symbolic values.
        lower, upper = constant(lower), constant(upper)
        if lower.sort != 'Real' or upper.sort != 'Real':
            raise TypeError('Box bounds must be numeric.')
        shape = broadcast(lower.shape, upper.shape)
        object.__setattr__(self, 'lower', lower)
        object.__setattr__(self, 'upper', upper)
        object.__setattr__(self, 'shape', shape)

    @classmethod
    def from_center(cls, center: object, radius: object) -> 'Box':
        # Construct box endpoints from an explicit center and radius.
        center, radius = constant(center), constant(radius)
        if radius.operator not in ('constant', 'tensor_constant'):
            raise TypeError('Box.from_center requires a concrete nonnegative radius.')
        values = constant_elements(radius)
        if any(value.sort != 'Real' or value.value < Fraction(0) for value in values):
            raise ValueError('Box radius must be nonnegative.')
        return cls(center - radius, center + radius)


@beartype
def In(value: object, domain: Box, *, axis: int | tuple[int, ...] | None = None) -> Expression:
    # Express membership in a box as explicit lower and upper constraints.
    expression = constant(value)
    if not isinstance(domain, Box):
        raise TypeError('In currently requires a Box domain.')
    if broadcast(expression.shape, domain.shape) != expression.shape:
        raise ValueError('Box bounds must broadcast to the input shape without expanding it.')
    return All((expression >= domain.lower) & (expression <= domain.upper), axis=axis)
