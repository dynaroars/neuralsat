from beartype import beartype
from collections.abc import Callable
import torch
from ....settings import Settings
from ....common.budget import Budget
from ...representation.graph.structure import Graph
from ...representation.state.cache import BoundCache
from ...constraints.affine.base import Condition
from ...constraints.domains.box import BoxDomain
from ..intervals.bounds import Bounds

Tightener = Callable[[Graph, dict[str, Bounds], str, tuple[Condition, ...], BoxDomain | None,
                      torch.Tensor, Settings, Budget | None, BoundCache], torch.Tensor]


@beartype
def unchanged(graph: Graph, values: dict[str, Bounds], output: str, constraints: tuple[Condition, ...],
              domain: BoxDomain | None, baseline: torch.Tensor, settings: Settings,
              budget: Budget | None, cache: BoundCache) -> torch.Tensor:
    # Preserve the ordinary constrained bound when a quantity requests no additional joint relaxation.
    return baseline
