from collections.abc import Callable
from dataclasses import dataclass
from beartype import beartype


@beartype
@dataclass(frozen=True)
class Scalar:
    # Validate scalar operands before applying a registered scalar evaluator.
    function: Callable

    def __call__(self, expression, operands, values, approximate):
        # Reject tensor or typed operands before invoking the scalar evaluator.
        if expression.shape or dict(expression.attributes).get('dtype', 'real') != 'real':
            raise NotImplementedError('This operation requires a tensor or typed evaluator.')
        return self.function(operands, approximate=approximate)


@beartype
@dataclass(frozen=True)
class Apply:
    # Apply a registered scalar function to evaluated operands.
    function: Callable

    def __call__(self, operands, *, approximate):
        # Pass evaluated scalar operands positionally to the bound function.
        return self.function(*operands)


@beartype
@dataclass(frozen=True)
class Reduce:
    # Fold evaluated scalar operands using a registered reduction function.
    function: Callable

    def __call__(self, operands, *, approximate):
        # Pass the evaluated operand sequence to the bound reduction function.
        return self.function(operands)
