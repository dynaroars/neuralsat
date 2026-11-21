from dataclasses import replace
from beartype import beartype
import torch
from ...search.domains.batch import DomainBatch
from ...search.result import OptimizationSearchResult
from ...abstraction.constraints.domains.box import BoxDomain
from ...abstraction.bounding.mining.pool import ConflictPool
from ...abstraction.bounding.clipping.context import initialize as initialize_clipping
from ...abstraction.bounding.clipping.schedule import advance as advance_clipping


@beartype
class OptimizationTask:
    # Supply upper-bound tightening and target rules to the shared branch-and-bound engine.
    def __init__(self, problem, inputs, retained, cache, settings, budget, target):
        # Retain the compiled objective and the already optimized root domain.
        self.problem, self.settings, self.budget, self.target = problem, settings, budget, target
        self.mining = ConflictPool(problem.graph, inputs, settings)
        initialize_clipping(problem.graph, inputs, cache, settings)
        self.resources = cache.resources
        self.root = DomainBatch.root(inputs, retained, cache, settings)
        self.domain = problem.domain or BoxDomain()
        self.closed = torch.full_like(retained, problem.floor)

    def evaluate(self, batch):
        # Bound all child objectives together using their inherited intervals and multipliers.
        cache = batch.cache
        cache.resources = self.resources
        advance_clipping(cache, batch.tensors['depth',], self.settings)
        self.mining.apply(batch, cache)
        constraints = tuple(condition.repeat(len(batch)) for condition in self.problem.constraints)
        result = replace(self.problem, inputs=batch.inputs, constraints=constraints).bound(
            settings=self.settings, budget=self.budget, target=self.target, cache=cache)
        improved = (result.upper < batch.tensors['bound',]).reshape(len(batch), -1).any(1)
        batch.tensors['bound',] = torch.minimum(batch.tensors['bound',], result.upper.detach())
        batch.retain(cache, update_inputs=self.settings.clipping != 'disabled')
        self.mining.observe(batch, improved)
        self.mining.release(batch)

    def prune(self, batch):
        # Remove empty coupled regions before they enter the relaxation optimizer.
        if not len(batch):
            return batch
        valid = self.domain.feasible(batch.inputs)
        valid &= ~batch.cache.tensors.get(('infeasible',), torch.zeros_like(valid))
        return batch.select(valid.nonzero().flatten())

    def probe(self, batch):
        # Request fixed-slope candidate upper bounds through the shared abstraction.
        return self.problem.probe(batch.inputs, batch.cache, self.settings)

    def combine_probe(self, values):
        # Prefer the partition with the strongest bound on its worst optimization child.
        return values.amin(1)

    def priority(self, bounds):
        # Prioritize the domains with the largest remaining objective ceiling.
        return bounds.reshape(bounds.shape[0], -1).amax(1)

    def empty_closed(self):
        # Start independent covering-bound accounting without any archived regions.
        return torch.full_like(self.closed, -torch.inf)

    def merge_closed(self, first, second):
        # Combine upper bounds over disjoint or overlapping covered regions conservatively.
        return torch.maximum(first, second)

    def upper(self, storage):
        # Combine archived and pending regions into the bound over the full root domain.
        upper = self.closed
        if len(storage):
            upper = torch.maximum(upper, storage.values(('bound',)).amax(0, keepdim=True).to(upper.device))
        return upper

    def stop(self, storage):
        # Stop once the entire domain cover satisfies the requested finite target.
        if self.target is not None and bool((self.upper(storage) < self.target).all()):
            return 'target'
        return None

    def result(self, storage, reason, splits):
        # Return the best covering upper bound available at the stopping point.
        return OptimizationSearchResult(self.upper(storage), reason, splits)
