from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
import gzip

from .evaluation import evaluate
from .declaration import NetworkDeclaration
from .expression import And, Expression, constant
from .vnnlib import read_vnnlib
from .working import ConstantEnclosure, enclose_constants


@dataclass(frozen=True, slots=True, init=False, eq=False)
class Specification:
    assertions: tuple[Expression, ...]
    symbols: Mapping[str, Expression]
    network: object | None
    source: Path | None
    version: str | None
    declarations: tuple[NetworkDeclaration, ...]

    def __init__(self, *assertions: Expression | bool,
                 symbols: Mapping[str, Expression] | None = None,
                 network: object | None = None, source: Path | None = None,
                 version: str | None = None,
                 declarations: tuple[NetworkDeclaration, ...] = ()) -> None:
        expressions = tuple(constant(value) for value in assertions)
        if any(expression.sort != 'Bool' or expression.shape for expression in expressions):
            raise TypeError('Specification assertions must be scalar Boolean expressions.')
        symbol_map = dict(symbols) if symbols is not None else {}
        for name, symbol in symbol_map.items():
            if not isinstance(symbol, Expression) or symbol.operator != 'symbol' or symbol.value != name:
                raise ValueError(f'Invalid declaration for {name!r}.')
        self.__collect_symbols(expressions, symbol_map)
        object.__setattr__(self, 'assertions', expressions)
        object.__setattr__(self, 'symbols', MappingProxyType(symbol_map))
        object.__setattr__(self, 'network', network)
        object.__setattr__(self, 'source', source)
        object.__setattr__(self, 'version', version)
        object.__setattr__(self, 'declarations', tuple(declarations))

    @classmethod
    def from_vnnlib(cls, path: str | Path, *, network: object | None = None) -> 'Specification':
        source = Path(path)
        reader = gzip.open if source.suffix == '.gz' else open
        with reader(source, 'rt', encoding='utf-8') as stream:
            document = read_vnnlib(stream.read())
        if network is not None and len(document.declarations) != 1:
            raise ValueError('network= requires exactly one declared network; multi-network bindings are not implemented yet.')
        return cls(*document.assertions, symbols=document.symbols, network=network,
                   source=source, version=document.version, declarations=document.declarations)

    @property
    def formula(self) -> Expression:
        return And(*self.assertions)

    def evaluate(self, values: Mapping[str, object], *, approximate: bool = False) -> bool:
        # Evaluate scalar assertions without claiming the outputs came from the network.
        if any(tensor.dtype != 'Real' for declaration in self.declarations
               for tensor in (*declaration.inputs, *declaration.outputs)):
            raise NotImplementedError('Typed VNNLIB evaluation is not implemented; exact scalar evaluation is not typed network validation.')
        return evaluate(self.formula, values, approximate=approximate)

    def enclose_constants(self, *, dtype: str = 'float32') -> tuple[ConstantEnclosure, ...]:
        return enclose_constants(self.assertions, dtype=dtype)

    def __bool__(self) -> bool:
        raise TypeError('A Specification has no Python truth value; submit it to a solver.')

    @staticmethod
    def __collect_symbols(expressions: tuple[Expression, ...], declarations: dict[str, Expression]) -> None:
        pending = list(expressions)
        visited: set[int] = set()
        while pending:
            expression = pending.pop()
            if id(expression) in visited:
                continue
            visited.add(id(expression))
            if expression.operator == 'symbol':
                previous = declarations.get(expression.value)
                if previous is not None and previous is not expression:
                    raise ValueError(f'Distinct symbols share the name {expression.value!r}.')
                declarations[expression.value] = expression
            pending.extend(expression.operands)
