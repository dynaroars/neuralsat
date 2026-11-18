from dataclasses import dataclass
from collections.abc import Mapping
from beartype import beartype

from ..core.expression import Expression
from ..applications.bitflip.words import ParameterBits
from .network import Network


@beartype
@dataclass(frozen=True, eq=False)
class ParameterizedNetwork:
    # Represent a network with immutable explicit parameter substitutions.
    original: Network
    parameters: Mapping[str, Expression]

    def __post_init__(self) -> None:
        # Validate replacement parameter names and layouts against the source network.
        object.__setattr__(self, 'parameters', self.original.bind_parameters(self.parameters))

    @property
    def parameter_bits(self) -> ParameterBits:
        # Expose symbolic parameter words with their original storage widths.
        values = dict(self.original.parameter_values)
        values.update(self.parameters)
        if values.keys() != self.original.parameters.keys():
            raise ValueError('Parameter bits require values for every declared network parameter.')
        return ParameterBits.from_values(values)

    def __call__(self, *values: object) -> Expression | tuple[Expression, ...]:
        # Record a symbolic invocation with the retained parameter replacements.
        return self.original(*values, parameters=self.parameters)

    def map(self, *values: object) -> Expression | tuple[Expression, ...]:
        # Record independent symbolic network applications along an explicit case axis.
        return self.original.map(*values, parameters=self.parameters)

    def with_parameter_bits(self, bits: ParameterBits) -> 'ParameterizedNetwork':
        # Construct a network expression with replacement words without changing its source network.
        return self.with_parameters(parameter_values(self.original, bits))

    def with_parameters(self, values: Mapping[str, object]) -> 'ParameterizedNetwork':
        # Construct a network expression with explicitly substituted parameter values.
        parameters = dict(self.parameters)
        parameters.update(self.original.bind_parameters(values))
        return ParameterizedNetwork(self.original, parameters)


@beartype
def parameter_values(network: Network, bits: ParameterBits) -> dict[str, Expression]:
    # Expose the explicitly bound parameter values without modifying the source network.
    if bits.words.keys() != network.parameters.keys():
        raise ValueError('Parameter bits must match every declared network parameter.')
    for name, word in bits.words.items():
        port = network.parameters[name]
        if port.shape != word.bits.shape[:-1] or port.dtype != word.dtype:
            raise ValueError(f'Parameter bits do not match the storage of {name!r}.')
    return {name: word.value for name, word in bits.words.items()}
