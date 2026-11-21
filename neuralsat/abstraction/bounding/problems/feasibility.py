from dataclasses import dataclass
from beartype import beartype
import torch
from ...representation.graph.structure import Graph
from ..intervals.bounds import Bounds
from ...representation.state.cache import BoundCache
from ...constraints.affine.splits import constraints as split_constraints
from ..intervals.propagation import propagate
from ..intervals.refinement import refine
from ..optimization.optimizer import optimize
from ...representation.wedges.identity import dense_identity
from ..clipping.prepare import prepare as clip


@beartype
@dataclass
class FeasibilityBound:
    # Bound conjunctive graph predicates and validate point assignments using shared abstraction operations.
    graph: Graph
    predicates: tuple
    constraints: tuple
    domain: object
    input_checks: tuple = ()

    def witness(self, inputs, cache=None, indices=None):
        # Return the first midpoint assignment satisfying every graph predicate under point-input propagation.
        if indices is not None:
            inputs = {name: value.select(indices) for name, value in inputs.items()}
        point = {name: (value.lower+value.upper)/2 for name, value in inputs.items()}
        values = propagate(self.graph, {name: Bounds(value, value) for name, value in point.items()})
        valid, _ = self.truth(values)
        if not valid.any():
            return None
        for index in valid.nonzero().flatten().tolist():
            assignment = {name: value[index].detach().clone() for name, value in point.items()}
            host = {name: value.cpu() for name, value in assignment.items()}
            if all(check.check(host) for check in self.input_checks):
                return assignment
        return None

    def truth(self, values):
        # Evaluate definite and possible satisfaction using strict or non-strict residual endpoints.
        prototype = next(iter(values.values())).lower
        definite = torch.ones(prototype.shape[0], dtype=torch.bool, device=prototype.device)
        possible = definite.clone()
        for node, relation in self.predicates:
            lo, hi = values[node].lower.reshape(-1, values[node].lower[0].numel()), values[node].upper.reshape(-1, values[node].upper[0].numel())
            tests = {'<': (hi < 0, lo < 0), '>': (hi < 0, lo < 0),
                     '<=': (hi <= 0, lo <= 0), '>=': (hi <= 0, lo <= 0),
                     '=': ((lo == 0) & (hi == 0), (lo <= 0) & (hi >= 0))}
            yes, maybe = tests[relation]
            definite &= yes.all(-1)
            possible &= maybe.all(-1)
        return definite, possible

    def bound(self, inputs, settings, budget, cache=None):
        # Refine all predicate residuals in chunks under the case's shared constraints.
        cache = BoundCache() if cache is None else cache
        constraints = tuple(condition.repeat(next(iter(inputs.values())).lower.shape[0]) for condition in self.constraints)
        splits = split_constraints(self.graph, inputs, cache, settings)
        constraints += splits
        clipping_constraints = constraints if settings.clipping_outputs else splits
        inputs, domain = clip(self.graph, inputs, cache, settings, clipping_constraints, self.domain, budget)
        if settings.clipping != 'disabled' and settings.clipping_outputs and self.constraints:
            cache.tensors['clip_cover',] = next(iter(inputs.values())).lower.new_zeros(next(iter(inputs.values())).lower.shape[0])
        values = refine(self.graph, inputs, settings, domain=domain, budget=budget, constraints=constraints, cache=cache)
        empty = torch.zeros(next(iter(inputs.values())).lower.shape[0], device=settings.device, dtype=torch.bool)
        for node, _ in self.predicates:
            reference = values[node]
            width = reference.lower[0].numel()
            low, high = reference.lower.reshape(-1, values[node].lower[0].numel()).clone(), reference.upper.reshape(-1, values[node].upper[0].numel()).clone()
            for start in range(0, width, settings.intermediate_chunk_size):
                if budget.expired:
                    break
                count = min(settings.intermediate_chunk_size, width-start)
                objective = dense_identity(reference, start, count)
                key = ('predicate', node, start)
                optimized = optimize(self.graph, values, {node: objective}, constraints,
                                     settings=settings, domain=domain, budget=budget, warm_state=cache.state(key))
                cache.retain(key, optimized, wedges=True)
                result = optimized.lower
                low[:, start:start+count] = torch.maximum(low[:, start:start+count], result[:, :count])
                high[:, start:start+count] = torch.minimum(high[:, start:start+count], -result[:, count:])
            # Contradictory residual intervals directly prove that the case has no feasible point.
            crossed = (low > high).any(-1)
            low = torch.where(crossed[:, None], reference.lower.reshape(-1, values[node].lower[0].numel()), low)
            high = torch.where(crossed[:, None], reference.upper.reshape(-1, values[node].upper[0].numel()), high)
            values[node] = Bounds(low.reshape_as(reference.lower), high.reshape_as(reference.upper))
            empty |= crossed
        definite, possible = self.truth(values)
        if self.predicates:
            possible &= ~empty
        margins = [torch.maximum(values[node].lower.reshape(-1, values[node].lower[0].numel()), -values[node].upper.reshape(-1, values[node].upper[0].numel())).amax(-1)
                   if relation == '=' else values[node].lower.reshape(-1, values[node].lower[0].numel()).amax(-1)
                   for node, relation in self.predicates]
        lower = torch.stack(margins).amax(0) if margins else next(iter(inputs.values())).lower.new_full(empty.shape, -torch.inf)
        input_possible = torch.ones_like(possible)
        for check in self.input_checks:
            input_possible &= check.possible(inputs)
        possible &= input_possible
        lower = torch.where(input_possible, lower, torch.inf)
        cache.retain_intervals(values)
        return values, definite & possible, possible, lower
