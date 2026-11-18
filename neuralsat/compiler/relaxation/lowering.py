from collections.abc import Mapping
from dataclasses import dataclass
from math import prod
from beartype import beartype
import torch
from ...settings import DEFAULTS, Settings
from ...language.core.expression import Expression
from ...language.specification import Specification
from ...abstraction.bounding.intervals.bounds import Bounds
from ...abstraction.representation.graph.structure import Graph
from ...abstraction.bounding.intervals.propagation import propagate
from ...abstraction.constraints.affine.nodes import NodeConstraint
from ...abstraction.bounding.problems.constrained import ConstrainedBound
from ..lowering.engine import Lowerer
from ..lowering.registry import conditions, relaxations
from ..domains.inference import couplings
from .pairing import relational_graph


@beartype
@dataclass(frozen=True)
class Guard:
    # Describe a node inequality and whether it applies separately to each output objective.
    node: str
    sign: int
    local: bool = False

    def constraint(self, name: str, values: dict[str, Bounds], output: str) -> NodeConstraint:
        # Build a node inequality with objective-local scope when required.
        prototype = values[self.node].lower
        scope = None
        if self.local:
            shape = values[output].lower.shape[1:]
            if tuple(prototype.shape[1:-1]) != tuple(shape):
                raise ValueError('Local conditions must align with the quantity output axes.')
            count, width = prod(shape), prototype.shape[-1]
            rows = torch.arange(count, device=prototype.device)
            # Attach local class conditions only to the matching output objective.
            scope = rows[:, None] == rows.repeat_interleave(width)[None]
        return NodeConstraint(name, self.node, prototype, sign=self.sign, scope=scope)


@beartype
@dataclass(frozen=True)
class Relaxation:
    # Describe a lowered quantity's output, guards, floor, and optional bound candidates.
    output: str
    guards: tuple[Guard, ...]
    floor: float
    certificates: tuple = ()


@beartype
def lower_relaxation(expression: Expression, specification: Specification, inputs: Mapping[str, Bounds],
                     *, networks: Mapping | None = None, settings: Settings = DEFAULTS) -> ConstrainedBound:
    # Compile a registered quantity and its assertions into one shared constrained graph.
    builder = Lowerer(specification, inputs, networks or {}, settings)
    # Lower explicit assertions and the registered quantity into one constrained graph.
    guards = [guard for assertion in specification.assertions
              for guard in conditions.resolve(assertion.operator)(builder, assertion)]
    relaxation = relaxations.resolve(expression.operator)(builder, expression)
    graph = Graph(tuple(builder.inputs), tuple(builder.nodes))
    if settings.relational_bounds:
        graph = relational_graph(builder, graph)
    values = propagate(graph, builder.inputs)
    guards.extend(relaxation.guards)
    constraints = tuple(guard.constraint(f'condition_{index}', values, relaxation.output)
                        for index, guard in enumerate(guards))
    return ConstrainedBound(graph, builder.inputs, relaxation.output, constraints, relaxation.floor,
                            couplings(specification, settings), relaxation.certificates)
