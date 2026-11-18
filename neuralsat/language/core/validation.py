from dataclasses import dataclass
from beartype import beartype


@beartype
@dataclass(frozen=True)
class Arity:
    # Validate that an operation receives an allowed number of operands.
    minimum: int
    maximum: int | None

    def __call__(self, expression) -> None:
        # Reject expressions whose operand count violates the operation contract.
        count = len(expression.operands)
        if count < self.minimum or (self.maximum is not None and count > self.maximum):
            raise ValueError(f'Invalid number of operands for {expression.operator}: {count}')


@beartype
@dataclass(frozen=True)
class Elementwise:
    # Validate operand sorts and broadcasting for elementwise language operations.
    arity: Arity
    input_sort: str | None
    output_sort: str

    def __call__(self, expression) -> None:
        # Validate operand sorts and the inferred elementwise broadcast shape.
        from ..tensor.shape import broadcast
        self.arity(expression)
        expected = self.input_sort or expression.operands[0].sort
        if any(value.sort != expected for value in expression.operands):
            raise TypeError(f'{expression.operator} requires {expected} operands.')
        if expression.sort != self.output_sort:
            raise TypeError(f'{expression.operator} produces {self.output_sort}.')
        if expression.shape != broadcast(*(value.shape for value in expression.operands)):
            raise ValueError('Elementwise operation shape must match its broadcast operands.')
        if expression.value is not None:
            raise ValueError('An operation cannot carry a literal value.')


@beartype
@dataclass(frozen=True)
class Extension:
    # Validate the shape and operand contract of a registered tensor extension.
    arity: Arity

    def __call__(self, expression) -> None:
        # Validate the operation-specific tensor shape and attribute contract.
        self.arity(expression)
        if expression.value is not None or expression.literal is not None:
            raise ValueError('Extended operations cannot carry scalar literal values.')
