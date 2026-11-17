from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from .expression import Expression, constant
from .tensor.node import node
from .tensor.shape import validate_shape
from .tensor.symbol import DTYPES


@dataclass(frozen=True, slots=True)
class Port:
    shape: tuple[int, ...]
    dtype: str = 'real'

    def __post_init__(self) -> None:
        validate_shape(self.shape)
        if self.dtype not in DTYPES:
            raise ValueError(f'Unsupported network port dtype: {self.dtype}')


@dataclass(frozen=True, slots=True, eq=False, init=False)
class Network:
    name: str
    inputs: Mapping[str, Port]
    outputs: Mapping[str, Port]
    parameters: Mapping[str, Port]
    source: object | None

    def __init__(self, name: str, *, inputs: Mapping[str, Port | tuple[int, ...]],
                 outputs: Mapping[str, Port | tuple[int, ...]], source: object | None = None,
                 parameters: Mapping[str, Port | tuple[int, ...]] | None = None) -> None:
        if not isinstance(name, str) or not name:
            raise ValueError('A network requires a nonempty name.')
        if not inputs or not outputs:
            raise ValueError('Declare at least one network input and output.')
        object.__setattr__(self, 'name', name)
        object.__setattr__(self, 'inputs', self.__ports(inputs))
        object.__setattr__(self, 'outputs', self.__ports(outputs))
        object.__setattr__(self, 'parameters', self.__ports(parameters or {}))
        object.__setattr__(self, 'source', source)

    @classmethod
    def from_onnx(cls, path: str | Path, *, inputs: Mapping[str, Port | tuple[int, ...]],
                  outputs: Mapping[str, Port | tuple[int, ...]],
                  parameters: Mapping[str, Port | tuple[int, ...]] | None = None) -> 'Network':
        source = Path(path)
        return cls(source.stem, inputs=inputs, outputs=outputs, parameters=parameters, source=source)

    def __call__(self, *values: object, parameters: Mapping[str, object] | None = None) -> Expression | tuple[Expression, ...]:
        return self.__invoke(values, parameters, mapped=False)

    def map(self, *values: object, parameters: Mapping[str, object] | None = None) -> Expression | tuple[Expression, ...]:
        return self.__invoke(values, parameters, mapped=True)

    def __invoke(self, values: tuple[object, ...], parameters: Mapping[str, object] | None,
                 *, mapped: bool) -> Expression | tuple[Expression, ...]:
        if len(values) != len(self.inputs):
            raise ValueError(f'{self.name} expects {len(self.inputs)} inputs, got {len(values)}.')
        inputs = tuple(self.__bind(value, port, mapped=mapped) for value, port in zip(values, self.inputs.values()))
        count = inputs[0].shape[0] if mapped else None
        if mapped and any(value.shape[0] != count for value in inputs):
            raise ValueError('Mapped network inputs must have the same leading case count.')
        overrides = parameters or {}
        unknown = set(overrides) - self.parameters.keys()
        if unknown:
            raise ValueError(f'Undeclared network parameters: {sorted(unknown)}')
        names = tuple(name for name in self.parameters if name in overrides)
        weights = tuple(self.__bind(overrides[name], self.parameters[name]) for name in names)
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
        if any(not isinstance(name, str) or not name for name in values):
            raise ValueError('Network port names must be nonempty strings.')
        return MappingProxyType({name: port if isinstance(port, Port) else Port(port) for name, port in values.items()})

    @staticmethod
    def __bind(value: object, port: Port, *, mapped: bool = False) -> Expression:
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
