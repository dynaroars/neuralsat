from beartype import beartype
import torch
from ..intervals.bounds import Bounds
from ...constraints.domains.box import BoxDomain
from .objective import IntermediateObjective
from .selection import requests
from .sharing import identical, intersect
from .slopes import policies as slope_policies


@beartype
class JointBounds:
    # Optimize requested intermediate bounds jointly while retaining every valid interval improvement.
    def __init__(self, graph, bounds, inputs, settings, domain, budget):
        # Allocate sparse unstable-coordinate objectives and optionally share exactly identical root domains.
        self.graph, self.bounds, self.budget = graph, bounds, budget
        self.batch = next(iter(inputs.values())).lower.shape[0]
        self.domain = BoxDomain() if domain is None else domain
        equivalent = ((settings.joint_share_identical or settings.joint_publish_identical)
                      and identical(inputs, self.domain) and identical(bounds, self.domain))
        self.shared = settings.joint_share_identical and equivalent
        self.publish_shared = settings.joint_publish_identical and equivalent and not self.shared
        count = 1 if self.shared else self.batch
        self.retained = {name: Bounds.from_validated(value.lower[:count].detach(), value.upper[:count].detach())
                         for name, value in bounds.items()}
        self.objectives = {}
        self.parameters = []
        seen = set()
        for name, positions in requests(graph, self.retained).items():
            allocation = slope_policies.resolve(settings.intermediate_slope_policy)(
                graph, name, positions, self.retained, settings, self.domain, budget)
            chunks = []
            for start in range(0, positions.numel(), settings.intermediate_chunk_size):
                if budget is not None and budget.expired:
                    break
                selected = positions[start:start+settings.intermediate_chunk_size]
                objective = IntermediateObjective(graph, name, selected, self.retained, settings, self.domain, allocation)
                chunks.append(objective)
                for parameter in objective.parameters:
                    if id(parameter) not in seen:
                        self.parameters.append(parameter)
                        seen.add(id(parameter))
            self.objectives[name] = chunks

    def evaluate(self):
        # Recompute differentiable intermediate enclosures and accumulate monotone valid bounds.
        values, refined = dict(self.retained), set(self.graph.inputs)
        for node in self.graph.nodes:
            for name in node.operator.refinement_inputs(node.parents):
                if name in refined:
                    continue
                values[name] = self.__refine(name, values)
                refined.add(name)
            computed = node.operator.interval(*(values[name] for name in node.parents))
            values[node.name] = self.__intersect(self.retained[node.name], computed.lower, computed.upper)
        self.retained = {name: Bounds.from_validated(value.lower.detach(), value.upper.detach()) for name, value in values.items()}
        return {name: Bounds.from_validated(value.lower.expand(self.batch, *value.lower.shape[1:]),
                             value.upper.expand(self.batch, *value.upper.shape[1:])) for name, value in values.items()}

    def __refine(self, name, values):
        # Scatter each sparse chunk into its original coordinates without losing endpoint gradients.
        reference = values[name]
        lower = reference.lower.unsqueeze(-1).flatten(1)
        upper = reference.upper.unsqueeze(-1).flatten(1)
        for objective in self.objectives.get(name, ()):
            if self.budget is not None and self.budget.expired:
                break
            result = objective.evaluate(values)
            count = objective.positions.numel()
            lower = lower.index_copy(1, objective.positions, result[:, :count])
            upper = upper.index_copy(1, objective.positions, -result[:, count:])
        return self.__intersect(reference, lower.reshape_as(reference.lower), upper.reshape_as(reference.upper))

    def __intersect(self, reference, lower, upper):
        # Keep valid monotone endpoints while propagating gradients through their current relaxations.
        tight_lower = torch.maximum(reference.lower, lower).detach()
        tight_upper = torch.minimum(reference.upper, upper).detach()
        valid = (torch.isfinite(lower) & torch.isfinite(upper)
                 & torch.isfinite(tight_lower) & torch.isfinite(tight_upper) & (tight_lower <= tight_upper))
        tight_lower = torch.where(valid, tight_lower, reference.lower.detach())
        tight_upper = torch.where(valid, tight_upper, reference.upper.detach())
        finite_lower = torch.where(valid, lower, torch.zeros_like(lower))
        finite_upper = torch.where(valid, upper, torch.zeros_like(upper))
        return Bounds.from_validated(tight_lower+(finite_lower-finite_lower.detach()),
                                     tight_upper+(finite_upper-finite_upper.detach()))

    def project(self):
        # Project every intermediate slope group through the same registered operator rules.
        seen = set()
        for chunks in self.objectives.values():
            for objective in chunks:
                objective.project(seen)

    def publish(self):
        # Transfer accumulated valid intervals back to the caller for inherited child bounds.
        retained = intersect(self.retained) if self.publish_shared else self.retained
        self.bounds.update({name: Bounds.from_validated(value.lower.expand(self.batch, *value.lower.shape[1:]).detach(),
                                         value.upper.expand(self.batch, *value.upper.shape[1:]).detach())
                            for name, value in retained.items()})
