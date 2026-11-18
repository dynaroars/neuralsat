from dataclasses import dataclass, field
from fractions import Fraction
from beartype import beartype


@beartype
@dataclass
class Cell:
    # Represent one scalar affine expression with exact rational coefficients and an exact offset.
    terms: dict = field(default_factory=dict)
    offset: Fraction = Fraction(0)

    def scaled(self, factor):
        # Scale all coefficients exactly and remove algebraically cancelled terms.
        return Cell({key: value*factor for key, value in self.terms.items() if value*factor}, self.offset*factor)

    def plus(self, other):
        # Combine matching symbolic coordinates before any floating-point enclosure is created.
        terms = dict(self.terms)
        for key, value in other.terms.items():
            terms[key] = terms.get(key, Fraction(0))+value
        return Cell({key: value for key, value in terms.items() if value}, self.offset+other.offset)


@beartype
@dataclass
class Form:
    # Associate row-major scalar affine forms with their symbolic tensor shape.
    shape: tuple
    cells: tuple[Cell, ...]
    dependencies: frozenset = frozenset()
