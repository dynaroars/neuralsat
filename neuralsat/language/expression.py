from dataclasses import dataclass
from fractions import Fraction

from .literal import Literal


@dataclass(frozen=True, slots=True, eq=False)
class Expression:
    operator: str
    operands: tuple['Expression', ...] = ()
    value: str | Fraction | bool | None = None
    sort: str = 'Real'
    literal: Literal | None = None
    shape: tuple[int, ...] = ()
    attributes: tuple[tuple[str, object], ...] = ()

    def __post_init__(self) -> None:
        from .tensor.shape import validate_shape
        validate_shape(self.shape)
        if not isinstance(self.attributes, tuple):
            raise TypeError('Expression attributes must be an immutable tuple.')
        if self.literal is not None:
            if not isinstance(self.literal, Literal) or self.operator != 'constant' or self.sort != 'Real':
                raise TypeError('Literal metadata belongs only to real numeric constants.')
            if self.value != self.literal.value:
                raise ValueError('A constant must retain its literal value exactly.')
        if not isinstance(self.operands, tuple):
            raise TypeError('Expression operands must be a tuple.')
        if self.sort not in ('Real', 'Bool'):
            raise ValueError(f'Unsupported scalar sort: {self.sort}')
        if self.operator == 'symbol':
            if not isinstance(self.value, str) or not self.value or self.operands:
                raise ValueError('A symbol requires a nonempty name and no operands.')
            return
        if self.operator == 'constant':
            expected = bool if self.sort == 'Bool' else Fraction
            if type(self.value) is not expected or self.operands or self.shape:
                raise TypeError(f'A {self.sort} constant requires {expected.__name__}.')
            return
        from .tensor.node import validate_extension
        if validate_extension(self):
            return
        validate_operation(self.operator, self.operands, self.sort)
        from .tensor.shape import broadcast
        if self.shape != broadcast(*(operand.shape for operand in self.operands)):
            raise ValueError('Elementwise operation shape must match its broadcast operands.')
        if self.value is not None:
            raise ValueError('An operation cannot carry a literal value.')

    def __bool__(self) -> bool:
        raise TypeError('Symbolic expressions have no Python truth value; use And, Or, or Not.')

    def __getitem__(self, index: object) -> 'Expression':
        from .tensor.indexing import index_expression
        return index_expression(self, index)

    def __iter__(self):
        raise TypeError('Symbolic tensors are not iterable; use explicit indexing or reductions.')

    def reshape(self, *shape: int | tuple[int, ...]) -> 'Expression':
        from .tensor.operations import Reshape
        return Reshape(self, shape[0] if len(shape) == 1 and isinstance(shape[0], tuple) else shape)

    def clamp(self, lower: object, upper: object) -> 'Expression':
        from .nonlinear.functions import Max, Min
        return Min(Max(self, lower), upper)

    def __matmul__(self, other: object) -> 'Expression':
        from .tensor.operations import MatMul
        return MatMul(self, other)

    def __rmatmul__(self, other: object) -> 'Expression':
        from .tensor.operations import MatMul
        return MatMul(other, self)

    def __add__(self, other: object) -> 'Expression':
        return operation('+', self, other)

    def __radd__(self, other: object) -> 'Expression':
        return operation('+', other, self)

    def __sub__(self, other: object) -> 'Expression':
        return operation('-', self, other)

    def __rsub__(self, other: object) -> 'Expression':
        return operation('-', other, self)

    def __neg__(self) -> 'Expression':
        return operation('-', self)

    def __mul__(self, other: object) -> 'Expression':
        return operation('*', self, other)

    def __rmul__(self, other: object) -> 'Expression':
        return operation('*', other, self)

    def __truediv__(self, other: object) -> 'Expression':
        return operation('/', self, other)

    def __rtruediv__(self, other: object) -> 'Expression':
        return operation('/', other, self)

    def __pow__(self, other: object) -> 'Expression':
        return operation('pow', self, other)

    def __rpow__(self, other: object) -> 'Expression':
        return operation('pow', other, self)

    def __abs__(self) -> 'Expression':
        return operation('abs', self)

    def __and__(self, other: object) -> 'Expression':
        return And(self, other)

    def __rand__(self, other: object) -> 'Expression':
        return And(other, self)

    def __or__(self, other: object) -> 'Expression':
        return Or(self, other)

    def __ror__(self, other: object) -> 'Expression':
        return Or(other, self)

    def __invert__(self) -> 'Expression':
        return Not(self)

    def __lt__(self, other: object) -> 'Expression':
        return operation('<', self, other)

    def __le__(self, other: object) -> 'Expression':
        return operation('<=', self, other)

    def __gt__(self, other: object) -> 'Expression':
        return operation('>', self, other)

    def __ge__(self, other: object) -> 'Expression':
        return operation('>=', self, other)

    def __eq__(self, other: object) -> 'Expression':
        return operation('=', self, other)

    def __ne__(self, other: object) -> 'Expression':
        return Not(operation('=', self, other))

    __hash__ = None


def constant(value: object) -> Expression:
    if isinstance(value, Expression):
        return value
    if type(value) is bool:
        return Expression('constant', value=value, sort='Bool')
    if isinstance(value, Literal):
        return Expression('constant', value=value.value, literal=value)
    if isinstance(value, (tuple, list)) or type(value).__module__.startswith('torch'):
        from .tensor.constants import tensor_constant
        return tensor_constant(value)
    if type(value) not in (int, float, Fraction):
        raise TypeError(f'Expected a scalar expression or number, got {type(value).__name__}.')
    return Expression('constant', value=Fraction(value))


def operation(operator: str, *values: object) -> Expression:
    from .tensor.shape import broadcast
    operands = tuple(constant(value) for value in values)
    sort = 'Bool' if operator in ('and', 'or', 'not', '=', '<', '<=', '>', '>=') else 'Real'
    return Expression(operator, operands, sort=sort, shape=broadcast(*(value.shape for value in operands)))


def validate_operation(operator: str, operands: tuple[Expression, ...], sort: str) -> None:
    if not all(isinstance(operand, Expression) for operand in operands):
        raise TypeError('Every operand must be an Expression.')
    arities = {'not': (1, 1), '-': (1, 2), '/': (2, 2), '=': (2, 2),
               '<': (2, 2), '<=': (2, 2), '>': (2, 2), '>=': (2, 2),
               'pow': (2, 2), 'exp': (1, 1), 'log': (1, 1),
               'sqrt': (1, 1), 'abs': (1, 1), 'sin': (1, 1), 'cos': (1, 1)}
    if operator in ('and', 'or'):
        minimum, maximum = 0, len(operands)
    elif operator in ('+', '*', 'min', 'max'):
        minimum, maximum = 2, len(operands)
    elif operator in arities:
        minimum, maximum = arities[operator]
    else:
        raise NotImplementedError(f'Unsupported operator: {operator}')
    if not minimum <= len(operands) <= maximum:
        raise ValueError(f'Invalid number of operands for {operator}: {len(operands)}')
    expected = 'Bool' if operator in ('and', 'or', 'not') else 'Real'
    if operator == '=':
        expected = operands[0].sort
    if any(operand.sort != expected for operand in operands):
        raise TypeError(f'{operator} requires {expected} operands.')
    result = 'Bool' if operator in ('and', 'or', 'not', '=', '<', '<=', '>', '>=') else 'Real'
    if sort != result:
        raise TypeError(f'{operator} produces {result}, not {sort}.')


def And(*values: object) -> Expression:
    return operation('and', *values)


def Or(*values: object) -> Expression:
    return operation('or', *values)


def Not(value: object) -> Expression:
    return operation('not', value)
