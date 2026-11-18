from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from beartype import beartype

from ...core.expression import Expression, Not
from ...tensor.node import node
from ...tensor.operations import Concat
from ...tensor.reductions import Any, Count
from ...tensor.symbol import Tensor
from .representation import Bits, FromBits, WIDTHS


@beartype
@dataclass(frozen=True, eq=False)
class WordBits:
    # Preserve a parameter word's bit expression and storage representation.
    bits: Expression
    dtype: str

    def __post_init__(self) -> None:
        # Validate the bit expression against its declared word width and storage representation.
        if self.dtype not in WIDTHS or self.bits.sort != 'Bool' or not self.bits.shape:
            raise ValueError('Parameter words require Boolean bits and a supported storage dtype.')
        if self.bits.shape[-1] != WIDTHS[self.dtype]:
            raise ValueError('The final bit axis must match the parameter storage width.')

    @classmethod
    def from_value(cls, value: Expression) -> 'WordBits':
        # Extract stored parameter bits while preserving the value's representation.
        attributes = dict(value.attributes)
        dtype = attributes.get('dtype', attributes.get('source_dtype'))
        if dtype not in WIDTHS:
            raise TypeError('Parameter bits require explicit storage dtypes; real-valued parameters have no bit width.')
        return cls(Bits(value, dtype=dtype), dtype)

    @property
    def value(self) -> Expression:
        # Decode the stored word representation into its symbolic numeric value.
        return FromBits(self.bits, dtype=self.dtype)

    def __xor__(self, other: 'WordBits') -> 'WordBits':
        # Construct wordwise XOR while preserving the stored parameter layout.
        if self.dtype != other.dtype or self.bits.shape != other.bits.shape:
            raise ValueError('XOR requires matching parameter word shapes and storage dtypes.')
        return WordBits(node('bitxor', (self.bits, other.bits), self.bits.shape, sort='Bool', dtype='bool'), self.dtype)


@beartype
@dataclass(frozen=True, eq=False)
class ParameterBits:
    # Group named parameter words without losing their individual layouts.
    words: Mapping[str, WordBits]

    def __post_init__(self) -> None:
        # Freeze the named word mapping after checking for nonempty parameter names.
        if not self.words or any(not name for name in self.words):
            raise ValueError('Parameter bits require nonempty named parameter storage.')
        object.__setattr__(self, 'words', MappingProxyType(dict(self.words)))

    @classmethod
    def from_values(cls, values: Mapping[str, Expression]) -> 'ParameterBits':
        # Assemble parameter words while preserving their individual widths and storage metadata.
        return cls({name: WordBits.from_value(value) for name, value in values.items()})

    def __xor__(self, other: 'ParameterBits') -> 'ParameterBits':
        # Construct wordwise XOR while preserving the stored parameter layout.
        if self.words.keys() != other.words.keys():
            raise ValueError('XOR requires exactly the same named parameters.')
        return ParameterBits({name: word ^ other.words[name] for name, word in self.words.items()})

    def __eq__(self, other: int) -> Expression:
        # Construct per-word equality predicates against the supplied bit pattern.
        if type(other) is not int or other != 0:
            raise ValueError('Compare a parameter mask with zero to select changed words.')
        return Not(self.__changed())

    def __ne__(self, other: int) -> Expression:
        # Construct per-word change predicates against the supplied bit pattern.
        return Not(self == other)

    def __bool__(self) -> bool:
        # Reject Python truth testing because symbolic conditions require explicit logical operations.
        raise TypeError('Symbolic parameter bits have no Python truth value.')

    def __changed(self) -> Expression:
        # Construct per-word change predicates for the stored parameter layout.
        return Concat(*(Any(word.bits, axis=-1).reshape(-1) for word in self.words.values()))


@beartype
def BitMasks(name: str, *, like: ParameterBits) -> ParameterBits:
    # Declare symbolic XOR masks with the same word layout as the stored parameters.
    if not name:
        raise ValueError('Bit masks require a nonempty name.')
    return ParameterBits({key: WordBits(Tensor(f'{name}[{key!r}]', shape=word.bits.shape, dtype='bool'), word.dtype)
                          for key, word in like.words.items()})


@beartype
def PopCount(value: ParameterBits) -> Expression:
    # Count set bits within each symbolic parameter word.
    return Concat(*(Count(word.bits, axis=-1).reshape(-1) for word in value.words.values()))
