from collections.abc import Callable
from beartype import beartype
import torch
from ....settings import DEFAULTS, Settings
from ....common.budget import Budget
from ...constraints.domains.box import BoxDomain
from ...representation.state.relaxation import BoundState
from ...constraints.affine.score import identity
from .policy import scope
from .engine import OptimizedBound, optimize as __optimize


@beartype
def optimize(graph, bounds, objectives, constraints=(), *, warm_state: BoundState | None = None,
             settings: Settings = DEFAULTS, domain: BoxDomain | None = None,
             budget: Budget | None = None, stop=None, active: torch.Tensor | Callable | None = None, score=identity,
             joint_inputs: dict | None = None) -> OptimizedBound:
    # Apply task-local settings throughout bound optimization, gradients, and checkpoint recomputation.
    with scope(settings):
        return __optimize(graph, bounds, objectives, constraints, warm_state=warm_state,
                          settings=settings, domain=domain, budget=budget, stop=stop, active=active,
                          score=score, joint_inputs=joint_inputs)
