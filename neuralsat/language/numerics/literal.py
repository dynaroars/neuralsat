from beartype import beartype
from dataclasses import dataclass, field
from fractions import Fraction
import re


@beartype
@dataclass(frozen=True, slots=True)
class Literal:
    # Retain an exact scalar value together with its original text and source type.
    text: str
    source_type: str | None = None
    value: Fraction = field(init=False)

    def __post_init__(self) -> None:
        # Validate that the exact value agrees with its preserved source spelling and type.
        if not isinstance(self.text, str) or not re.fullmatch(
            r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?', self.text, flags=re.ASCII
        ):
            raise ValueError('A literal must be a finite decimal or integer string.')
        object.__setattr__(self, 'value', Fraction(self.text))
