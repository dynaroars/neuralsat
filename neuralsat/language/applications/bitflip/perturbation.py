from beartype import beartype
from ...core.expression import Expression, constant
from ...tensor.node import node
from ...tensor.reductions import Count
from .representation import Bits, FromBits


@beartype
def Flip(value: object, mask: object, *, dtype: str) -> Expression:
    # Construct a symbolic XOR perturbation without changing the original value.
    bits, mask = Bits(value, dtype=dtype), constant(mask)
    if mask.sort != 'Bool' or mask.shape != bits.shape:
        raise ValueError('Flip mask must be Boolean with shape (*value.shape, storage_bits).')
    changed = node('bitxor', (bits, mask), bits.shape, sort='Bool', dtype='bool')
    return FromBits(changed, dtype=dtype)


@beartype
def FlipBudget(mask: object, maximum: int, *, axis: int | None = None) -> Expression:
    # Constrain the number of changes induced by a symbolic bit mask.
    if type(maximum) is not int or maximum < 0:
        raise ValueError('Flip budget must be a nonnegative integer.')
    return Count(mask, axis=axis) <= maximum
