from beartype import beartype
from dataclasses import replace
import torch
from ...abstraction.representation.state.cache import BoundCache
from ...search.domains.batch import DomainBatch
from ...search.result import VerificationSearchResult
from ...search.leaves import complete
from ..witnesses.failed import FailedMidpoints
from ...abstraction.bounding.mining.pool import ConflictPool
from ...abstraction.bounding.mining.scope import original_boxes
from ...abstraction.bounding.clipping.context import initialize as initialize_clipping
from ...abstraction.bounding.clipping.schedule import advance as advance_clipping


@beartype
class VerificationTask:
    # Supply conjunctive feasibility bounds and stopping rules to the shared branch-and-bound engine.
    def __init__(self, problem, inputs, settings, budget, policy, cache=None):
        # Retain the compiled objective and initialize witness and closed-region accounting.
        self.problem, self.settings, self.budget = problem, settings, budget
        self.mining = ConflictPool(problem.graph, inputs, settings)
        self.assignment = None
        prototype = next(iter(inputs.values())).lower
        self.closed = prototype.new_tensor(torch.inf)
        cache = BoundCache() if cache is None else cache
        initialize_clipping(problem.graph, inputs, cache, settings)
        self.resources = cache.resources
        policy.prepare(inputs, cache, settings)
        self.root = DomainBatch.root(inputs, prototype.new_full((prototype.shape[0],), -torch.inf), cache, settings)
        self.midpoints = FailedMidpoints(problem, self.root, settings)
        self.evaluate(self.root, replace(settings, slope_iterations=0, optimize_intermediate=False))
        self.root = self.prune(self.root)
        retained = ('slope', 'slope_present', 'beta', 'optimized', 'wedge')
        self.root.tensors = {key: value for key, value in self.root.tensors.items()
                             if not (key[0] == 'cache' and key[1] in retained)}
        if len(self.root) and self.assignment is None and not budget.expired:
            self.evaluate(self.root)
        self.mining.root = self.root.select(torch.arange(len(self.root), device=prototype.device))

    def evaluate(self, batch, settings=None):
        # Check a candidate batch and warm-start every predicate chunk from its parent cache.
        if self.assignment is None:
            self.assignment = self.midpoints.search(batch)
        if self.assignment is not None:
            return
        cache = batch.cache
        cache.resources = self.resources
        advance_clipping(cache, batch.tensors['depth',], self.settings)
        self.mining.apply(batch, cache)
        configured = self.settings if settings is None else settings
        previous = batch.tensors['bound',].clone()
        _, _, possible, lower = self.problem.bound(batch.inputs, configured, self.budget, cache=cache)
        cover = cache.tensors.pop(('clip_cover',), None)
        if cover is not None:
            self.closed = torch.minimum(self.closed, cover.amin())
        batch.tensors['bound',] = torch.maximum(batch.tensors['bound',], lower.detach())
        batch.tensors['terminal',] = ~possible
        batch.retain(cache, update_inputs=configured.clipping != 'disabled')
        # Output-clipped objective certificates must not escape their restricted region.
        if cover is None:
            empty = cache.tensors.get(('infeasible',), torch.zeros_like(possible))
            proved = ~possible & ~empty
            full = proved & ~original_boxes(self.mining, batch) if self.mining.enabled else None
            self.mining.observe(batch, proved)
            self.mining.infer(self.problem, batch, proved, lower, previous, self.budget, supplied_cache=cache, full=full)
        self.mining.release(batch)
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
        if self.mining.enabled and bool(empty.any()):
            self.mining.infer(self.problem, batch, torch.zeros_like(empty), None, None, self.budget, full=empty)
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

    def empty_closed(self):
        # Start independent covering-bound accounting without any archived regions.
        return torch.full_like(self.closed, torch.inf)

    def merge_closed(self, first, second):
        # Combine lower bounds over disjoint or overlapping covered regions conservatively.
        return torch.minimum(first, second)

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
