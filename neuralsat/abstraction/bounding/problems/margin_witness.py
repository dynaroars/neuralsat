from fractions import Fraction
from beartype import beartype


@beartype
def satisfies(case, names, values, index):
    # Validate each exact affine predicate against conservative point-computation endpoints.
    for row, strict in zip(case.rows, case.strict, strict=True):
        maximum = row.offset
        for (identity, coordinate), coefficient in row.terms.items():
            interval = values[names[identity]]
            endpoint = interval.upper if coefficient >= 0 else interval.lower
            maximum += coefficient*Fraction(float(endpoint[index].flatten()[coordinate]))
        if maximum > 0 or (strict and maximum == 0):
            return False
    return True
