from dataclasses import dataclass
from beartype import beartype
import torch
from ..intervals.bounds import Bounds
from ...constraints.affine.predicates import PredicateConstraint
from ...constraints.affine.base import Constraint
from ...constraints.affine.score import PredicateScore
from ..propagation.probe import fixed
from ..intervals.policies import policies as probe_intervals
from ..intervals.propagation import propagate
from ..intervals.refinement import refine
from ..optimization.optimizer import optimize
from ...constraints.affine.splits import constraints as split_constraints
from ..intervals.support import terms as support_terms
from .margin_witness import satisfies
from .predicate_target import PredicateTarget
from ..clipping.prepare import prepare as clip


@beartype
@dataclass
class MarginProblem:
    # Bound batched exact affine predicates over a shared computation graph without application-specific dispatch.
    graph: object
    names: dict
    cases: tuple
    domain: object

    def witness(self, inputs, cache=None, indices=None):
        # Return a point only when its original case and exact input boundaries are all satisfied.
        if indices is not None:
            inputs = {name: value.select(indices) for name, value in inputs.items()}
        point = {name: value.lower+(value.upper-value.lower)/2 for name, value in inputs.items()}
        values = propagate(self.graph, {name: Bounds(value, value) for name, value in point.items()})
        identities = cache.tensors['case_id',]
        identities = (identities if indices is None else identities[indices]).tolist()
        host = {name: value.detach().cpu() for name, value in point.items()}
        endpoints = {name: Bounds.from_validated(values[name].lower.detach().cpu(), values[name].upper.detach().cpu())
                     for name in set(self.names.values())}
        for index, identity in enumerate(identities):
            case = self.cases[identity]
            assignment = {name: value[index] for name, value in host.items()}
            if satisfies(case, self.names, endpoints, index) and all(check.check(assignment) for check in case.checks):
                return {name: point[name][index].detach().clone() for name in case.inputs}
        return None

    def bound(self, inputs, settings, budget, cache):
        # Bound all active specification margins in one CROWN optimization with inherited split state.
        constraints = split_constraints(self.graph, inputs, cache, settings)
        objectives = {name: cache.tensors['coefficient', name] for name in self.names.values()}
        clipping_constraints = constraints
        if settings.clipping != 'disabled' and settings.clipping_outputs and objectives:
            initial = propagate(self.graph, inputs)
            offset = cache.tensors['row_bias',]+self.correction(initial, cache)
            active = cache.tensors['row_active',]
            coefficients = {name: value*active.reshape(*active.shape, *((1,)*(value.ndim-2)))
                            for name, value in objectives.items()}
            clipping_constraints += (Constraint('__clip_predicates', coefficients, -torch.where(active, offset, 0.)),)
            cache.tensors['clip_cover',] = offset.new_zeros(offset.shape[0])
        inputs, domain = clip(self.graph, inputs, cache, settings, clipping_constraints, self.domain, budget)
        values = refine(self.graph, inputs, settings, budget=budget, cache=cache, constraints=constraints, domain=domain)
        correction = self.correction(values, cache)
        active = cache.tensors['row_active',]
        offset = cache.tensors['row_bias',]+correction
        predicate = PredicateConstraint('__predicates', objectives, -offset, active)
        constraints += (predicate,)
        score = PredicateScore(offset, active, predicate.name)
        margins = self.interval(values, cache)
        target = PredicateTarget(active, cache.tensors['row_strict',], margins)
        if objectives:
            optimized = optimize(self.graph, values, objectives, constraints, warm_state=cache.state(('verification',)),
                                 settings=settings, budget=budget, active=target.active, stop=target, domain=domain, score=score, joint_inputs=inputs)
            cache.retain(('verification',), optimized, wedges=True, scale=score.denominator(optimized.state))
            margins = torch.maximum(margins, optimized.lower)
        excluded = ((margins > 0) | ((margins >= 0) & cache.tensors['row_strict',])) & active
        possible = ~excluded.any(1)
        identities = cache.tensors['case_id',]
        for identity in identities.unique().tolist():
            indices = (identities == identity).nonzero().flatten()
            selected = {name: value.select(indices) for name, value in inputs.items()}
            for check in self.cases[identity].checks:
                possible[indices] &= check.possible(selected)
        lower = torch.where(active, margins, -torch.inf).amax(1)
        cache.tensors['margins',] = margins.detach()
        cache.retain_intervals(values)
        return values, torch.zeros_like(possible), possible, lower

    def correction(self, values, cache):
        # Bound coefficient enclosure uncertainty without changing the exact witness predicates.
        correction = torch.zeros_like(cache.tensors['row_bias',])
        for name in set(self.names.values()):
            error = cache.tensors['coefficient_error', name]
            terms = torch.minimum(error*values[name].lower[:, None], torch.zeros_like(error))
            correction += terms.unsqueeze(-1).flatten(2).sum(-1)
        return correction

    def interval(self, values, cache):
        # Retain the direct interval lower bound when it is tighter than affine propagation.
        lower = cache.tensors['row_bias',].clone()+self.correction(values, cache)
        for name in set(self.names.values()):
            coefficient = cache.tensors['coefficient', name]
            terms = support_terms(coefficient, values[name].lower[:, None], values[name].upper[:, None])
            lower += terms.unsqueeze(-1).flatten(2).sum(-1)
        return lower

    def probe(self, inputs, cache, settings):
        # Score candidate partitions from fixed-slope lower margins without mutating their retained state.
        policy = probe_intervals.resolve(settings.probe_interval_policy)
        values = policy.intervals(self.graph, inputs, cache)
        objectives = {name: cache.tensors['coefficient', name] for name in self.names.values()}
        lower = self.interval(values, cache)
        if objectives:
            result = fixed(self.graph, values, objectives, cache, ('verification',), settings, self.domain)
            lower = policy.combine(result.lower+cache.tensors['row_bias',]+self.correction(values, cache), lower)
        return torch.where(cache.tensors['row_active',], lower, -torch.inf).amax(1)
