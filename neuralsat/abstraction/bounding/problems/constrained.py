from dataclasses import dataclass
from beartype import beartype
import torch
from ....settings import DEFAULTS, Settings
from ..intervals.bounds import Bounds
from ...representation.state.cache import BoundCache
from ..intervals.propagation import propagate
from ..propagation.probe import fixed
from ..intervals.policies import policies as probe_intervals
from ...constraints.affine.splits import constraints as split_constraints
from dataclasses import replace
from ...constraints.affine.base import Condition
from ...representation.graph.structure import Graph
from ..optimization.optimizer import OptimizedBound, optimize
from ..intervals.refinement import refine
from ...representation.state.relaxation import BoundState
from ...representation.wedges.identity import dense_identity
from ...constraints.domains.box import BoxDomain
from ....common.budget import Budget
from .target import UpperTarget
from ..clipping.prepare import prepare as clip
from .refinement import Tightener, unchanged


@beartype
@dataclass(frozen=True)
class ConstrainedResult:
    # Retain the constrained upper bound and the shared optimizer's state and history.
    upper: torch.Tensor
    history: tuple[torch.Tensor, ...]
    optimized: OptimizedBound


@beartype
@dataclass(frozen=True)
class ConstrainedBound:
    # Bind a graph, input domains, objective, and constraints for shared upper-bound optimization.
    graph: Graph
    inputs: dict[str, Bounds]
    output: str
    constraints: tuple[Condition, ...]
    floor: float
    domain: BoxDomain | None = None
    certificates: tuple = ()
    tightener: Tightener = unchanged

    def prepare(self, settings: Settings = DEFAULTS, budget: Budget | None = None, cache: BoundCache | None = None):
        # Refine intermediate intervals and construct negated output objectives for upper bounding.
        values = refine(self.graph, self.inputs, settings, domain=self.domain, budget=budget, constraints=self.constraints, cache=cache)
        reference = values[self.output]
        count = reference.lower[0].numel()
        # Negate each output objective so lower-bound propagation produces upper bounds.
        objective = dense_identity(reference, 0, count)[:, count:]
        return values, {self.output: objective}

    def bound(self, *, settings: Settings = DEFAULTS, warm_state: BoundState | None = None,
              budget: Budget | None = None, target: float | None = None,
              cache: BoundCache | None = None) -> ConstrainedResult:
        # Optimize a constrained output bound and intersect it with its interval ceiling.
        cache = BoundCache() if cache is None else cache
        constraints = self.constraints + split_constraints(self.graph, self.inputs, cache, settings)
        inputs, domain = clip(self.graph, self.inputs, cache, settings, constraints, self.domain, budget)
        values, objectives = replace(self, inputs=inputs, domain=domain, constraints=constraints).prepare(settings, budget, cache)
        warm_state = cache.state(('output', self.output)) if warm_state is None else warm_state
        optimized = optimize(self.graph, values, objectives, constraints, settings=settings, warm_state=warm_state,
                             domain=domain, budget=budget, joint_inputs=inputs,
                             stop=None if target is None else UpperTarget(target, self.floor))
        cache.retain(('output', self.output), optimized, wedges=True)
        cache.retain_intervals(values)
        shape = values[self.output].upper.shape
        ceiling = values[self.output].upper
        # Intersect optimized and interval bounds before applying the quantity's floor.
        upper = torch.minimum(-optimized.lower.reshape(shape), ceiling).clamp(min=self.floor)
        history = tuple(torch.minimum(-value.reshape(shape), ceiling).clamp(min=self.floor) for value in optimized.history)
        if target is None or not bool((upper < target).all()):
            refined = self.tightener(self.graph, values, self.output, constraints, domain, upper,
                                     settings, budget, cache)
            if refined is not upper:
                upper = refined.clamp(min=self.floor)
                history += (upper.detach(),)
        return ConstrainedResult(upper, history, optimized)

    def probe(self, inputs, cache, settings):
        # Bound the candidate output with fixed parent slopes and no optimized constraint multipliers.
        policy = probe_intervals.resolve(settings.probe_interval_policy)
        values = policy.intervals(self.graph, inputs, cache)
        reference = values[self.output]
        count = reference.lower[0].numel()
        objectives = {self.output: dense_identity(reference, 0, count)[:, count:]}
        result = fixed(self.graph, values, objectives, cache, ('output', self.output), settings, self.domain)
        lower = policy.combine(result.lower.reshape_as(reference.upper), -reference.upper)
        upper = (-lower).clamp(min=self.floor)
        return -upper.reshape(upper.shape[0], -1).amax(1)
