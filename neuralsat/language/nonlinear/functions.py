from ..expression import Expression, operation


def Exp(value: object) -> Expression:
    return operation('exp', value)


def Log(value: object) -> Expression:
    return operation('log', value)


def Sqrt(value: object) -> Expression:
    return operation('sqrt', value)


def Pow(base: object, exponent: object) -> Expression:
    return operation('pow', base, exponent)


def Abs(value: object) -> Expression:
    return operation('abs', value)


def Min(*values: object) -> Expression:
    return operation('min', *values)


def Max(*values: object) -> Expression:
    return operation('max', *values)


def Sin(value: object) -> Expression:
    return operation('sin', value)


def Cos(value: object) -> Expression:
    return operation('cos', value)
