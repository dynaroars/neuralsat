from beartype import beartype
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from ..core.expression import Expression, constant
from ..tensor.node import node
from ..tensor.shape import validate_shape
from ..tensor.symbol import DTYPES
from ..applications.bitflip.words import ParameterBits


@beartype
@dataclass(frozen=True, slots=True)
class Port:
    # Describe a named network input or output with an explicit shape and dtype.
    shape: tuple[int, ...]
    dtype: str = 'real'

    def __post_init__(self) -> None:
        # Validate the network port's declared shape and numeric type.
        validate_shape(self.shape)
        if self.dtype not in DTYPES:
            raise ValueError(f'Unsupported network port dtype: {self.dtype}')


@beartype
@dataclass(frozen=True, slots=True, eq=False, init=False)
class Network:
    # Record symbolic executions of a bound model with explicit input and output ports.
    name: str
    inputs: Mapping[str, Port]
    outputs: Mapping[str, Port]
    parameters: Mapping[str, Port]
    source: object | None
    parameter_values: Mapping[str, Expression]

    def __init__(self, name: str, *, inputs: Mapping[str, Port | tuple[int, ...]],
                 outputs: Mapping[str, Port | tuple[int, ...]], source: object | None = None,
                 parameters: Mapping[str, Port | tuple[int, ...]] | None = None,
                 parameter_values: Mapping[str, object] | None = None) -> None:
        # Bind an immutable network identity, explicit ports, source, and parameter metadata.
        if not isinstance(name, str) or not name:
            raise ValueError('A network requires a nonempty name.')
        if not inputs or not outputs:
            raise ValueError('Declare at least one network input and output.')
        object.__setattr__(self, 'name', name)
        object.__setattr__(self, 'inputs', self.__ports(inputs))
        object.__setattr__(self, 'outputs', self.__ports(outputs))
        object.__setattr__(self, 'parameters', self.__ports(parameters or {}))
        object.__setattr__(self, 'source', source)
        values = {key: constant(value) for key, value in (parameter_values or {}).items()}
        if values.keys() - self.parameters.keys():
            raise ValueError('Parameter values must refer to declared network parameters.')
        for key, value in values.items():
            if value.operator not in ('constant', 'tensor_constant'):
                raise ValueError('Stored parameter values must be concrete constants.')
            self.__bind(value, self.parameters[key])
        object.__setattr__(self, 'parameter_values', MappingProxyType(values))

    @property
    def parameter_bits(self) -> ParameterBits:
        # Expose symbolic parameter words with their original storage widths.
        if self.parameter_values.keys() != self.parameters.keys():
            raise ValueError('Parameter bits require stored values for every declared network parameter.')
        return ParameterBits.from_values(self.parameter_values)

    def with_parameter_bits(self, bits: ParameterBits):
        # Construct a network expression with replacement words without changing its source network.
        from .parameterized import parameter_values
        return self.with_parameters(parameter_values(self, bits))

    def with_parameters(self, values: Mapping[str, object]):
        # Construct a network expression with explicitly substituted parameter values.
        from .parameterized import ParameterizedNetwork
        return ParameterizedNetwork(self, self.bind_parameters(values))

    def bind_parameters(self, values: Mapping[str, object]) -> Mapping[str, Expression]:
        # Create an explicit parameter binding without mutating the network definition.
        unknown = values.keys() - self.parameters.keys()
        if unknown:
            raise ValueError(f'Undeclared network parameters: {sorted(unknown)}')
        return MappingProxyType({name: self.__bind(values[name], port)
                                 for name, port in self.parameters.items() if name in values})

    @classmethod
    def from_quantized(cls, path: str | Path, *, model: object,
                       inputs: Mapping[str, Port | tuple[int, ...]],
                       outputs: Mapping[str, Port | tuple[int, ...]]) -> 'Network':
        # Bind a checkpoint state dictionary to a separately supplied model definition.
        from .checkpoint import from_quantized
        return from_quantized(cls, path, model=model, inputs=inputs, outputs=outputs)

    @classmethod
    def from_onnx(cls, path: str | Path, *, inputs: Mapping[str, Port | tuple[int, ...]],
                  outputs: Mapping[str, Port | tuple[int, ...]] | None = None,
                  parameters: Mapping[str, Port | tuple[int, ...]] | None = None) -> 'Network':
        # Bind ONNX inputs and infer output ports in model order unless explicitly declared.
        source = Path(path)
        if outputs is None:
            from ...model.onnx.signature import infer
            inputs = cls.__ports(inputs)
            names, signature = infer(source, {name: (port.shape, port.dtype) for name, port in inputs.items()})
            inputs = {name: inputs[name] for name in names}
            outputs = {name: Port(shape, dtype) for name, (shape, dtype) in signature.items()}
        return cls(source.stem, inputs=inputs, outputs=outputs, parameters=parameters, source=source)

    def __call__(self, *values: object, parameters: Mapping[str, object] | None = None) -> Expression | tuple[Expression, ...]:
        # Record an explicit symbolic network invocation and its parameter bindings.
        return self.__invoke(values, parameters, mapped=False)

    def map(self, *values: object, parameters: Mapping[str, object] | None = None) -> Expression | tuple[Expression, ...]:
        # Record independent symbolic network applications along an explicit case axis.
        return self.__invoke(values, parameters, mapped=True)

    def __invoke(self, values: tuple[object, ...], parameters: Mapping[str, object] | None,
                 *, mapped: bool) -> Expression | tuple[Expression, ...]:
        # Record one network call and bind all output expressions to its shared call marker.
        if len(values) != len(self.inputs):
            raise ValueError(f'{self.name} expects {len(self.inputs)} inputs, got {len(values)}.')
        inputs = tuple(self.__bind(value, port, mapped=mapped) for value, port in zip(values, self.inputs.values()))
        count = inputs[0].shape[0] if mapped else None
        if mapped and any(value.shape[0] != count for value in inputs):
            raise ValueError('Mapped network inputs must have the same leading case count.')
        overrides = self.bind_parameters(parameters or {})
        names, weights = tuple(overrides), tuple(overrides.values())
        call = object()
        outputs = tuple(node('network_map' if mapped else 'network', (*inputs, *weights),
                             (count, *port.shape) if mapped else port.shape,
                             sort='Bool' if port.dtype == 'bool' else 'Real',
                             network=self, call=call, output=name, dtype=port.dtype,
                             parameter_names=names, input_count=len(inputs), independent_cases=mapped)
                        for name, port in self.outputs.items())
        return outputs[0] if len(outputs) == 1 else outputs

    @staticmethod
    def __ports(values: Mapping[str, Port | tuple[int, ...]]) -> Mapping[str, Port]:
        # Validate and normalize explicit network port declarations.
        if any(not isinstance(name, str) or not name for name in values):
            raise ValueError('Network port names must be nonempty strings.')
        return MappingProxyType({name: port if isinstance(port, Port) else Port(port) for name, port in values.items()})

    @staticmethod
    def __bind(value: object, port: Port, *, mapped: bool = False) -> Expression:
        # Bind supplied symbolic arguments to network ports with matching shapes and types.
        expression = constant(value)
        shape = expression.shape[1:] if mapped and expression.shape else expression.shape
        if shape != port.shape or (mapped and not expression.shape):
            raise ValueError(f'Network port shape {port.shape} does not match {expression.shape}.')
        if expression.sort != ('Bool' if port.dtype == 'bool' else 'Real'):
            raise TypeError('Network input sort does not match the declared port.')
        dtype = dict(expression.attributes).get('dtype', dict(expression.attributes).get('source_dtype', 'real'))
        if dtype != 'real' and port.dtype != 'real' and dtype != port.dtype:
            raise TypeError(f'Network port dtype {port.dtype} does not match {dtype}; casts must be explicit.')
        return expression
