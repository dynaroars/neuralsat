from dataclasses import dataclass, field
from fractions import Fraction
import re


@dataclass(frozen=True, slots=True)
class Literal:
    text: str
    source_type: str | None = None
    value: Fraction = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.text, str) or not re.fullmatch(
            r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?', self.text, flags=re.ASCII
        ):
            raise ValueError('A literal must be a finite decimal or integer string.')
        object.__setattr__(self, 'value', Fraction(self.text))
