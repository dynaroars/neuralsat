from beartype import beartype
from dataclasses import replace
import torch
from ...abstraction.representation.state.cache import BoundCache
from ...search.domains.batch import DomainBatch
from ...search.result import VerificationSearchResult
from ...search.leaves import complete


@beartype
class VerificationTask:
    # Supply conjunctive feasibility bounds and stopping rules to the shared branch-and-bound engine.
    def __init__(self, problem, inputs, settings, budget, policy, cache=None):
        # Retain the compiled objective and initialize witness and closed-region accounting.
        self.problem, self.settings, self.budget = problem, settings, budget
        self.assignment = None
        prototype = next(iter(inputs.values())).lower
        self.closed = prototype.new_tensor(torch.inf)
        cache = BoundCache() if cache is None else cache
        policy.prepare(inputs, cache, settings)
        self.root = DomainBatch.root(inputs, prototype.new_full((prototype.shape[0],), -torch.inf), cache, settings)
        self.evaluate(self.root, replace(settings, slope_iterations=0, optimize_intermediate=False))
        self.root = self.prune(self.root)
        retained = ('slope', 'slope_present', 'beta', 'optimized', 'wedge')
        self.root.tensors = {key: value for key, value in self.root.tensors.items()
                             if not (key[0] == 'cache' and key[1] in retained)}
        if len(self.root) and self.assignment is None and not budget.expired:
            self.evaluate(self.root)

    def evaluate(self, batch, settings=None):
        # Check a candidate batch and warm-start every predicate chunk from its parent cache.
        if self.assignment is None:
            self.assignment = self.problem.witness(batch.inputs, cache=batch.cache)
        if self.assignment is not None:
            return
        cache = batch.cache
        configured = self.settings if settings is None else settings
        _, _, possible, lower = self.problem.bound(batch.inputs, configured, self.budget, cache=cache)
        batch.tensors['bound',] = torch.maximum(batch.tensors['bound',], lower.detach())
        batch.tensors['terminal',] = ~possible
        batch.retain(cache)
        pending = possible.nonzero().flatten()
        if pending.numel() and not self.budget.expired:
            selected = batch.select(pending)
            resolved, self.assignment = complete(self.problem, selected.inputs, selected.cache, self.settings, self.budget)
            batch.tensors['terminal',][pending] |= resolved
            if self.assignment is None:
                closed = pending[resolved]
                batch.tensors['bound',][closed] = batch.tensors['bound',][closed].clamp(min=0)

    def prune(self, batch):
        # Archive proven regions and return only domains that still need examination.
        if not len(batch):
            return batch
        empty = ~self.problem.domain.feasible(batch.inputs)
        empty |= batch.cache.tensors.get(('infeasible',), torch.zeros_like(empty))
        batch.tensors['bound',] = torch.where(empty, torch.inf, batch.tensors['bound',])
        terminal = batch.tensors['terminal',] | empty
        self.closed = torch.minimum(self.closed, batch.tensors['bound',][terminal].amin() if terminal.any() else self.closed)
        return batch.select((~terminal).nonzero().flatten())

    def probe(self, batch):
        # Request cheap candidate margins without recording trial witnesses or pruning trial domains.
        return self.problem.probe(batch.inputs, batch.cache, self.settings)

    def combine_probe(self, values):
        # Match NeuralSAT's maximum-child-margin reducer for filtered strong branching.
        return values.amax(1)

    def priority(self, bounds):
        # Prioritize domains with the lowest remaining verification margin.
        return -bounds.flatten(1).amax(1) if bounds.ndim > 1 else -bounds

    def stop(self, storage):
        # Stop immediately on a valid witness or exhaustion of all unresolved domains.
        if self.assignment is not None:
            return 'witness'
        if not len(storage):
            return 'complete'
        return None

    def result(self, storage, reason, splits):
        # Report the worst retained margin together with feasibility and the stopping reason.
        lower = self.closed
        if len(storage):
            lower = torch.minimum(lower, storage.values(('bound',)).amin().to(lower.device))
        status = 'unknown' if len(storage) else 'unsat'
        if self.assignment is not None:
            status = 'sat'
        return VerificationSearchResult(status, reason, self.assignment, lower, splits)
