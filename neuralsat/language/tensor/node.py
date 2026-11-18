from beartype import beartype

from ..core.expression import Expression


@beartype
def node(operator: str, operands: tuple[Expression, ...], shape: tuple[int, ...],
         *, sort: str = 'Real', **attributes: object) -> Expression:
    # Construct a tensor expression with immutable attributes and a registered operation contract.
    return Expression(operator, operands, sort=sort, shape=shape, attributes=tuple(attributes.items()))
