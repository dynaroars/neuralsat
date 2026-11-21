from types import SimpleNamespace
import torch
from neuralsat.search.domains.batch import DomainBatch
from neuralsat.search.policies.alternatives import AlternativeResult, alternatives
from neuralsat.search.policies.result import BranchResult


def root(count=1):
    # Build independent two-dimensional root boxes with recognizable objective identities.
    values = torch.zeros((count, 2), device='cuda', dtype=torch.float64)
    return DomainBatch({('input_lower', 'x'): values, ('input_upper', 'x'): values+1,
                        ('bound',): values[:, 0]-10, ('depth',): values[:, 0].long(),
                        ('terminal',): values[:, 0].bool(), ('objective',): torch.arange(count, device='cuda')})


class Task:
    # Model verification accounting independently of neural relaxation implementation details.
    def __init__(self, batch, settings):
        # Retain original roots and an independent mutable stopping budget.
        self.root, self.settings = batch, settings
        self.budget = SimpleNamespace(expired=False)
        self.closed = batch.tensors['bound',].new_tensor(torch.inf)
        self.assignment = None
        self.evaluated = []

    def empty_closed(self):
        # Represent the absence of proven regions in a lower-bound cover.
        return torch.full_like(self.closed, torch.inf)

    def merge_closed(self, first, second):
        # Combine lower bounds over every region in a cover.
        return torch.minimum(first, second)

    def priority(self, bounds):
        # Rank larger verification margins ahead of smaller ones during exploratory selection.
        return -bounds.reshape(len(bounds), -1).amax(1)

    def evaluate(self, batch):
        # Improve all child bounds while leaving every child unresolved.
        self.evaluated.extend(batch.tensors['objective',].tolist())
        batch.tensors['bound',].fill_(-1)

    def prune(self, batch):
        # Remove only proven children and preserve their covering lower bounds.
        terminal = batch.tensors['terminal',]
        if terminal.any():
            self.closed = torch.minimum(self.closed, batch.tensors['bound',][terminal].amin())
        return batch.select((~terminal).nonzero().flatten())

    def stop(self, storage):
        # Interpret exhaustion as completion only for the ordinary covering search frontier.
        return 'witness' if self.assignment is not None else ('complete' if not len(storage) else None)

    def result(self, storage, reason, splits):
        # Expose the final cover for exact geometric regression checks.
        return SimpleNamespace(storage=storage, reason=reason, splits=splits)


class Policy:
    # Generate two independent coordinate partitions and optionally expire immediately after splitting.
    def __init__(self, expire=False):
        # Retain a deterministic timeout injection for the shared engine's post-split guard.
        self.expire = expire

    def split(self, batch, task):
        # Leave ordinary unresolved leaves unbranchable so restoration is observable without more work.
        return BranchResult(batch.select(torch.empty(0, device='cuda', dtype=torch.long)),
                            torch.zeros(len(batch), device='cuda', dtype=torch.bool))


@alternatives.register(Policy)
def split(policy, batch, task, count):
    # Produce complete side-major alternative pairs with explicit source-parent identities.
    count = min(count, 2)
    parent = torch.arange(len(batch), device='cuda').repeat_interleave(count)
    coordinate = torch.arange(count, device='cuda').repeat(len(batch))
    children = batch.select(parent.repeat(2))
    width = parent.numel()
    rows = torch.arange(width, device='cuda')
    lower = children.tensors['input_lower', 'x']
    upper = children.tensors['input_upper', 'x']
    midpoint = (lower[rows, coordinate]+upper[rows, coordinate])/2
    upper[rows, coordinate] = midpoint
    lower[rows+width, coordinate] = midpoint
    children.tensors['depth',] += 1
    if policy.expire:
        task.budget.expired = True
    return AlternativeResult(children, parent.repeat(2), torch.arange(width, device='cuda').repeat(2))
