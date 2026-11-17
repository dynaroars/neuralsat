from fractions import Fraction
import math


def evaluate_numeric(operator: str, values: list[Fraction | float], *, approximate: bool) -> Fraction | float:
    value = values[0]
    if operator == 'abs':
        return abs(value)
    if operator == 'min':
        return min(values)
    if operator == 'max':
        return max(values)
    if operator == 'pow':
        return __power(value, values[1], approximate=approximate)
    if operator == 'sqrt':
        if value < 0:
            raise ValueError('Sqrt requires a nonnegative real value.')
        if isinstance(value, Fraction):
            numerator = math.isqrt(value.numerator)
            denominator = math.isqrt(value.denominator)
            if numerator**2 == value.numerator and denominator**2 == value.denominator:
                return Fraction(numerator, denominator)
    if operator == 'log' and value <= 0:
        raise ValueError('Log requires a positive real value.')
    if not approximate:
        raise ValueError(f'{operator} requires approximate=True for numerical evaluation.')
    functions = {'exp': math.exp, 'log': math.log, 'sqrt': math.sqrt, 'sin': math.sin, 'cos': math.cos}
    return functions[operator](value)


def __power(base: Fraction | float, exponent: Fraction | float, *, approximate: bool) -> Fraction | float:
    if exponent == int(exponent):
        return base ** int(exponent)
    if base == 0 and exponent < 0:
        raise ZeroDivisionError('Zero cannot be raised to a negative power.')
    if base < 0:
        raise NotImplementedError('Noninteger powers of negative bases are not supported in real evaluation.')
    if not approximate:
        raise ValueError('Noninteger powers require approximate=True for numerical evaluation.')
    return math.pow(base, exponent)
