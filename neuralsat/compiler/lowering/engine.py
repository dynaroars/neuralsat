from beartype import beartype
from dataclasses import dataclass
from collections.abc import Mapping
from ...settings import DEFAULTS, Settings
from ...language.specification import Specification
from ...language.core.expression import Expression
from ...abstraction.bounding.intervals.bounds import Bounds
from ...abstraction.representation.graph.structure import Graph, Node
from ...abstraction.operators import Constant, Operator
from .constants import tensor_value
from ..domains.inference import constants
from ...abstraction.operators.enclosure import EnclosedConstant
import torch
from ...common.discovery import discover
from .registry import numeric, predicates


@beartype
@dataclass
class LoweredSpecification:
    # Retain a specification together with its graph and symbolic-to-node bindings.
    original: Specification
    graph: Graph
    inputs: dict[str, Bounds]
    expressions: dict[int, str]
    predicates: dict[int, tuple[str, str]]


@beartype
class Lowerer:
    # Build shared graph nodes through registered expression and predicate handlers.
    def __init__(self, specification: Specification, inputs: Mapping[str, Bounds], networks: Mapping,
                 settings: Settings = DEFAULTS):
        # Bind the specification and inputs and initialize shared expression and model caches.
        self.specification, self.inputs, self.networks, self.settings = specification, dict(inputs), dict(networks), settings
        discover(__package__+'.handlers')
        self.nodes, self.expressions, self.predicates, self.calls = [], {}, {}, {}
        self.models, self.executions = {}, {}
        self.names = set(inputs)
        self.anchor = next(iter(inputs), None)
        if self.anchor is None:
            raise ValueError('Provide at least one symbolic input domain to lower a specification.')

    def append(self, expression: Expression | None, operator: Operator, parents: tuple[str, ...]) -> str:
        # Append a uniquely named graph node and record its originating expression.
        index = len(self.nodes)
        while f'expression_{index}' in self.names:
            index += 1
        name = f'expression_{index}'
        self.names.add(name)
        self.nodes.append(Node(name, operator, tuple(parents)))
        if expression is not None:
            self.expressions[id(expression)] = name
        return name

    def numeric(self, expression: Expression) -> str:
        # Lower a numeric expression once and reuse its graph node on subsequent references.
        key = id(expression)
        if key in self.expressions:
            return self.expressions[key]
        return numeric.resolve(expression.operator)(self, expression)

    def symbol(self, expression: Expression) -> str:
        # Validate the input tensor shape and associate the expression with its graph input name.
        if expression.value not in self.inputs:
            raise ValueError(f'Missing symbolic input domain: {expression.value}')
        if tuple(self.inputs[expression.value].lower.shape[1:]) != expression.shape:
            raise ValueError('Input bounds must have shape (subproblems, *symbol.shape).')
        self.expressions[id(expression)] = expression.value
        return expression.value

    def constant(self, expression: Expression) -> str:
        # Emit a fixed tensor anchored to the current graph input.
        lower = constants(expression, self.settings, 'lower')
        upper = constants(expression, self.settings, 'upper')
        operator = Constant(lower) if torch.equal(lower, upper) else EnclosedConstant(lower, upper)
        return self.append(expression, operator, (self.anchor,))

    def lower(self) -> LoweredSpecification:
        # Translate all asserted predicates and return their shared graph and symbol bindings.
        for assertion in self.specification.assertions:
            self.predicate(assertion)
        return LoweredSpecification(self.specification, Graph(tuple(self.inputs), tuple(self.nodes)),
                                    self.inputs, self.expressions, self.predicates)

    def predicate(self, expression: Expression) -> None:
        # Dispatch a symbolic condition to its registered lowering handler.
        predicates.resolve(expression.operator)(self, expression)


@beartype
def lower(specification: Specification, inputs: Mapping[str, Bounds], *, networks: Mapping | None = None,
          settings: Settings = DEFAULTS) -> LoweredSpecification:
    # Translate all asserted predicates and return their shared graph and symbol bindings.
    return Lowerer(specification, inputs, networks or {}, settings).lower()
