from beartype import beartype
import torch
from ....settings import Settings
from ..intervals.bounds import Bounds
from ...representation.graph.structure import Graph
from ...representation.state.relaxation import BoundState


@beartype
def initialize(graph: Graph, bounds: dict[str, Bounds], rows: int, settings: Settings) -> BoundState:
    # Allocate each operator's relaxation parameters for every subproblem and objective.
    state = BoundState()
    for node in graph.nodes:
        value = node.operator.initialize_slope(tuple(bounds[name] for name in node.parents), rows)
        if value is not None:
            if value.shape[:2] != (bounds[node.name].lower.shape[0], rows):
                raise ValueError(f'{node.name}: relaxation parameters must start with batch and objective axes.')
            state.slope[node.name] = value.to(getattr(torch, settings.slope_dtype)).detach().clone()
    return state


@beartype
def project(graph: Graph, state: BoundState) -> None:
    # Project operator slopes and nonnegative constraint multipliers into their allowed domains.
    for node in graph.nodes:
        if node.name in state.slope:
            node.operator.project_slope(state.slope[node.name])
    for value in state.beta.values():
        value.clamp_(min=0)
