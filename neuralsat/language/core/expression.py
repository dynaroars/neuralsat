from beartype import beartype
from dataclasses import dataclass
from fractions import Fraction

from ..numerics.literal import Literal


@beartype
@dataclass(frozen=True, slots=True, eq=False)
class Expression:
    # Represent an immutable symbolic node whose Python operators construct further expressions.
    operator: str
    operands: tuple['Expression', ...] = ()
    value: str | Fraction | bool | None = None
    sort: str = 'Real'
    literal: Literal | None = None
    shape: tuple[int, ...] = ()
    attributes: tuple[tuple[str, object], ...] = ()

    def __post_init__(self) -> None:
        # Validate immutable operands, exact literal metadata, and the registered operation contract.
        from ..tensor.shape import validate_shape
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
        if any(not isinstance(value, Expression) for value in self.operands):
            raise TypeError('Every operand must be an Expression.')
        from .schema import definition
        definition(self.operator).validate(self)

    def __bool__(self) -> bool:
        # Reject Python truth testing because symbolic conditions require explicit logical operations.
        raise TypeError('Symbolic expressions have no Python truth value; use And, Or, or Not.')

    def __getitem__(self, index: object) -> 'Expression':
        # Construct a symbolic selection and validate its resulting shape.
        from ..tensor.indexing import index_expression
        return index_expression(self, index)

    def __iter__(self):
        # Reject implicit iteration because symbolic tensors require explicit indexing or reductions.
        raise TypeError('Symbolic tensors are not iterable; use explicit indexing or reductions.')

    def reshape(self, *shape: int | tuple[int, ...]) -> 'Expression':
        # Normalize tuple or positional dimensions before constructing a symbolic reshape.
        from ..tensor.operations import Reshape
        return Reshape(self, shape[0] if len(shape) == 1 and isinstance(shape[0], tuple) else shape)

    def clamp(self, lower: object, upper: object) -> 'Expression':
        # Construct symbolic clipping using the supplied lower and upper limits.
        from ..nonlinear.functions import Clip
        return Clip(self, lower=lower, upper=upper)

    def __matmul__(self, other: object) -> 'Expression':
        # Construct a symbolic matrix product and validate operand dimensions.
        from ..tensor.operations import MatMul
        return MatMul(self, other)

    def __rmatmul__(self, other: object) -> 'Expression':
        # Construct a matrix product with this expression as the right operand.
        from ..tensor.operations import MatMul
        return MatMul(other, self)

    def __add__(self, other: object) -> 'Expression':
        # Construct symbolic addition without evaluating its operands.
        return operation('+', self, other)

    def __radd__(self, other: object) -> 'Expression':
        # Construct symbolic addition with the concrete operand in its original position.
        return operation('+', other, self)

    def __sub__(self, other: object) -> 'Expression':
        # Construct symbolic subtraction with the operand order preserved.
        return operation('-', self, other)

    def __rsub__(self, other: object) -> 'Expression':
        # Construct symbolic subtraction with the left operand preserved.
        return operation('-', other, self)

    def __neg__(self) -> 'Expression':
        # Construct a symbolic negation without evaluating the operand.
        return operation('-', self)

    def __mul__(self, other: object) -> 'Expression':
        # Construct symbolic multiplication without evaluating its operands.
        return operation('*', self, other)

    def __rmul__(self, other: object) -> 'Expression':
        # Construct symbolic multiplication with the concrete operand on the left.
        return operation('*', other, self)

    def __truediv__(self, other: object) -> 'Expression':
        # Construct a symbolic quotient without rounding either operand.
        return operation('/', self, other)

    def __rtruediv__(self, other: object) -> 'Expression':
        # Preserve the numerator and denominator when constructing a reverse quotient.
        return operation('/', other, self)

    def __pow__(self, other: object) -> 'Expression':
        # Construct symbolic exponentiation with this expression as the base.
        return operation('pow', self, other)

    def __rpow__(self, other: object) -> 'Expression':
        # Construct symbolic exponentiation with this expression as the exponent.
        return operation('pow', other, self)

    def __abs__(self) -> 'Expression':
        # Construct the symbolic absolute value of this expression.
        return operation('abs', self)

    def __and__(self, other: object) -> 'Expression':
        # Construct a symbolic conjunction instead of evaluating Python truth values.
        return And(self, other)

    def __rand__(self, other: object) -> 'Expression':
        # Construct a symbolic conjunction with the left operand preserved.
        return And(other, self)

    def __or__(self, other: object) -> 'Expression':
        # Construct a symbolic disjunction instead of evaluating Python truth values.
        return Or(self, other)

    def __ror__(self, other: object) -> 'Expression':
        # Construct a symbolic disjunction with the left operand preserved.
        return Or(other, self)

    def __invert__(self) -> 'Expression':
        # Construct the logical negation of this symbolic condition.
        return Not(self)

    def __lt__(self, other: object) -> 'Expression':
        # Construct a symbolic strict less-than condition.
        return operation('<', self, other)

    def __le__(self, other: object) -> 'Expression':
        # Construct a symbolic less-than-or-equal condition.
        return operation('<=', self, other)

    def __gt__(self, other: object) -> 'Expression':
        # Construct a symbolic strict greater-than condition.
        return operation('>', self, other)

    def __ge__(self, other: object) -> 'Expression':
        # Construct a symbolic greater-than-or-equal condition.
        return operation('>=', self, other)

    def __eq__(self, other: object) -> 'Expression':
        # Construct symbolic equality rather than comparing Python object identities.
        return operation('=', self, other)

    def __ne__(self, other: object) -> 'Expression':
        # Construct symbolic disequality by negating equality.
        return Not(operation('=', self, other))

    __hash__ = None


@beartype
def constant(value: object) -> Expression:
    # Promote values to symbolic constants while retaining exact literals and existing expressions.
    if isinstance(value, Expression):
        return value
    if type(value) is bool:
        return Expression('constant', value=value, sort='Bool')
    if isinstance(value, Literal):
        return Expression('constant', value=value.value, literal=value)
    if isinstance(value, (tuple, list)) or type(value).__module__.startswith('torch'):
        from ..tensor.constants import tensor_constant
        return tensor_constant(value)
    if type(value) not in (int, float, Fraction):
        raise TypeError(f'Expected a scalar expression or number, got {type(value).__name__}.')
    return Expression('constant', value=Fraction(value))


@beartype
def operation(operator: str, *values: object) -> Expression:
    # Promote operands to expressions and infer their common broadcast shape.
    from ..tensor.shape import broadcast
    operands = tuple(constant(value) for value in values)
    from .schema import definition
    sort = definition(operator).sort
    return Expression(operator, operands, sort=sort, shape=broadcast(*(value.shape for value in operands)))


@beartype
def And(*values: object) -> Expression:
    # Construct a conjunction of all supplied symbolic conditions.
    return operation('and', *values)


@beartype
def Or(*values: object) -> Expression:
    # Construct a disjunction of the supplied symbolic conditions.
    return operation('or', *values)


@beartype
def Not(value: object) -> Expression:
    # Construct the logical negation of a symbolic condition.
    return operation('not', value)
