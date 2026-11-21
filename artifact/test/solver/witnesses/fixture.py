import torch
from neuralsat.search.domains.batch import DomainBatch


def root():
    # Build two roots with multiple input tensors and distinct original specification identities.
    lower = torch.zeros((2, 2), device='cuda', dtype=torch.float64)
    return DomainBatch({('input_lower', 'x'): lower, ('input_upper', 'x'): lower+1,
                        ('input_lower', 'y'): lower[:, :1].clone(), ('input_upper', 'y'): lower[:, :1]+1,
                        ('bound',): lower[:, 0]-1, ('depth',): lower[:, 0].long(),
                        ('terminal',): lower[:, 0].bool(), ('objective',): torch.arange(2, device='cuda'),
                        ('cache', 'case_id'): torch.tensor([5, 7], device='cuda')})


class Problem:
    # Track which deterministic candidates reach a simple original-input witness validator.
    def __init__(self):
        # Record selected original batch rows without accepting any default root midpoint.
        self.calls = []

    def witness(self, inputs, cache=None, indices=None):
        # Accept exactly the midpoint assignments whose first input lies above the original threshold.
        count = next(iter(inputs.values())).lower.shape[0]
        selected = torch.arange(count, device='cuda') if indices is None else indices
        self.calls.append(selected.tolist())
        point = {name: (value.lower[selected]+value.upper[selected])/2 for name, value in inputs.items()}
        valid = (point['x'] > .75).all(1)
        if valid.any():
            index = int(valid.nonzero()[0, 0])
            return {name: value[index].clone() for name, value in point.items()}
        return None
