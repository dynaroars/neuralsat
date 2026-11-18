from beartype import beartype
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
import gzip

from .core.evaluation import evaluate
from .models.declaration import NetworkDeclaration
from .core.expression import And, Expression
from .vnnlib.reader import read_vnnlib
from .numerics.working import ConstantEnclosure, enclose_constants
from .session.assertions import assertions as validate_assertions, symbols as collect_symbols


@beartype
@dataclass(frozen=True, slots=True, init=False, eq=False)
class Specification:
    # Retain immutable declarations, assertions, imports, and original specification metadata.
    assertions: tuple[Expression, ...]
    symbols: Mapping[str, Expression]
    network: object | None
    source: Path | None
    version: str | None
    declarations: tuple[NetworkDeclaration, ...]
    imports: tuple['Specification', ...]

    def __init__(self, *assertions: Expression | bool,
                 symbols: Mapping[str, Expression] | None = None,
                 network: object | None = None, source: Path | None = None,
                 version: str | None = None,
                 declarations: tuple[NetworkDeclaration, ...] = (),
                 imports: tuple['Specification', ...] = ()) -> None:
        # Freeze declarations and assertions while validating symbol identities and Boolean sorts.
        expressions = validate_assertions(assertions)
        symbol_map = collect_symbols(expressions, declared=symbols)
        object.__setattr__(self, 'assertions', expressions)
        object.__setattr__(self, 'symbols', MappingProxyType(symbol_map))
        object.__setattr__(self, 'network', network)
        object.__setattr__(self, 'source', source)
        object.__setattr__(self, 'version', version)
        object.__setattr__(self, 'declarations', tuple(declarations))
        object.__setattr__(self, 'imports', imports)

    @classmethod
    def from_vnnlib(cls, path: str | Path, *, network: object | None = None) -> 'Specification':
        # Construct a specification from the official parser's declarations and assertions.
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
        # Combine the stored assertions into a single symbolic conjunction.
        return And(*self.assertions)

    def evaluate(self, values: Mapping[str, object], *, approximate: bool = False) -> bool:
        # Evaluate scalar assertions without claiming the outputs came from the network.
        self.__validate_evaluation()
        return evaluate(self.formula, values, approximate=approximate)

    def enclose_constants(self, *, dtype: str = 'float32') -> tuple[ConstantEnclosure, ...]:
        # Produce computational enclosures without changing the original specification constants.
        return enclose_constants(self.assertions, dtype=dtype)

    def __bool__(self) -> bool:
        # Reject Python truth testing because symbolic conditions require explicit logical operations.
        raise TypeError('A Specification has no Python truth value; submit it to a solver.')

    def __validate_evaluation(self) -> None:
        # Reject assignments that cannot be interpreted as supported scalar specification evaluation.
        pending, visited = [self], set()
        while pending:
            specification = pending.pop()
            if id(specification) in visited:
                continue
            visited.add(id(specification))
            if any(tensor.dtype != 'Real' for declaration in specification.declarations
                   for tensor in (*declaration.inputs, *declaration.outputs)):
                raise NotImplementedError('Typed VNNLIB evaluation is not implemented; exact scalar evaluation is not typed network validation.')
            pending.extend(specification.imports)
