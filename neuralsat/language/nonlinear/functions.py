from beartype import beartype
from ..core.expression import Expression, operation


@beartype
def Exp(value: object) -> Expression:
    # Construct a symbolic exponential expression without evaluating its operand.
    return operation('exp', value)


@beartype
def Log(value: object) -> Expression:
    # Construct a symbolic logarithm expression without evaluating its operand.
    return operation('log', value)


@beartype
def Sqrt(value: object) -> Expression:
    # Construct a symbolic square root expression without evaluating its operand.
    return operation('sqrt', value)


@beartype
def Pow(base: object, exponent: object) -> Expression:
    # Construct symbolic exponentiation without evaluating its operands.
    return operation('pow', base, exponent)


@beartype
def Abs(value: object) -> Expression:
    # Construct an elementwise symbolic absolute value.
    return operation('abs', value)


@beartype
def Min(*values: object) -> Expression:
    # Construct the elementwise minimum of symbolic operands.
    return operation('min', *values)


@beartype
def Max(*values: object) -> Expression:
    # Construct the elementwise maximum of symbolic operands.
    return operation('max', *values)


@beartype
def Clip(value: object, *, lower: object, upper: object) -> Expression:
    # Construct symbolic clipping between explicit lower and upper limits.
    return Min(Max(value, lower), upper)


@beartype
def Sin(value: object) -> Expression:
    # Construct a symbolic sine expression.
    return operation('sin', value)


@beartype
def Cos(value: object) -> Expression:
    # Construct a symbolic cosine expression.
    return operation('cos', value)
