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
        from ..mining.context import Context
        from ..mining.preparation import preparations
        from ..mining.policy import policies
        context = Context(graph, bounds, objectives, tuple(constraints), settings, domain, budget, score, stop)
        prepared, scored, replays = preparations.resolve(settings.hidden_mining)(context, warm_state)
        result = __optimize(graph, bounds, objectives, prepared, warm_state=warm_state,
                          settings=settings, domain=domain, budget=budget, stop=stop, active=active,
                          score=scored, joint_inputs=joint_inputs, replays=replays)
        if warm_state is not None:
            result.state.mining = dict(warm_state.mining)
        iterations = settings.slope_iterations if warm_state is None else settings.branch_iterations
        if not iterations or (stop is not None and stop(result.lower)):
            return result
        return policies.resolve(settings.hidden_mining)(context, result, warm_state)
