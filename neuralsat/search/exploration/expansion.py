from beartype import beartype
import torch
from ..domains.batch import DomainBatch
from ..policies.result import BranchResult


@beartype
class BatchExpansion:
    # Fill an exploratory bound batch with complete nested partitions using the ordinary branch policy.
    def __init__(self, policy, target):
        # Retain the ranked decision policy and the configured exploratory child count.
        self.policy, self.target = policy, target

    def split(self, batch, task):
        # Expand several split levels without discarding unbranchable leaves or exceeding split limits.
        first = self.policy.split(batch, task)
        frontier, count = first.children, first.count
        blocked = torch.zeros(len(frontier), device=first.branched.device, dtype=torch.bool)
        allowance = task.remaining_splits
        while len(frontier) < self.target and not task.budget.expired:
            eligible = ~blocked
            if task.settings.search_depth is not None:
                eligible &= frontier.tensors['depth',] < task.settings.search_depth
            selected = eligible.nonzero().flatten()[:self.target-len(frontier)]
            if allowance is not None:
                selected = selected[:max(0, allowance-count)]
            if not selected.numel():
                break
            decision = self.policy.split(frontier.select(selected), task)
            keep = torch.ones(len(frontier), device=blocked.device, dtype=torch.bool)
            keep[selected] = False
            untouched = keep.nonzero().flatten()
            failed = selected[~decision.branched]
            frontier = DomainBatch.concatenate((frontier.select(untouched), decision.children, frontier.select(failed)))
            blocked = torch.cat((blocked[untouched], torch.zeros(len(decision.children), device=blocked.device, dtype=torch.bool),
                                 torch.ones(failed.numel(), device=blocked.device, dtype=torch.bool)))
            count += decision.count
        return BranchResult(frontier, first.branched, splits=count)
