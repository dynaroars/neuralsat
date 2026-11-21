from beartype import beartype
import torch
from .roots import RootBoxes


@beartype
class FailedMidpoints:
    # Suppress only previously rejected deterministic midpoints of unchanged original root boxes.
    def __init__(self, problem, root, settings):
        # Bind rejection state to one immutable solver problem and its original case ordering.
        self.problem = problem
        self.roots = RootBoxes(root, settings.witness_cache_bytes)
        self.failed = torch.zeros(self.roots.count, device=root.tensors['objective',].device, dtype=torch.bool)

    def search(self, batch):
        # Validate every changed box and each unseen root midpoint through the existing witness validator.
        if not len(batch):
            return None
        inputs = batch.inputs
        if not self.roots.count:
            return self.problem.witness(inputs, cache=batch.cache)
        identities = batch.tensors['objective',]
        matching = self.roots.match(inputs, identities, batch.tensors.get(('cache', 'case_id')))
        safe = identities.clamp(0, self.roots.count-1)
        rows = torch.arange(len(batch), device=identities.device)
        first = torch.full((self.roots.count,), len(batch), dtype=torch.long, device=identities.device)
        first.scatter_reduce_(0, safe, torch.where(matching, rows, len(batch)), reduce='amin')
        selected = (~matching | (~self.failed[safe] & (rows == first[safe]))).nonzero().flatten()
        if not selected.numel():
            return None
        assignment = self.problem.witness(inputs, cache=batch.cache, indices=selected)
        if assignment is None:
            self.failed[identities[selected[matching[selected]]]] = True
        return assignment
