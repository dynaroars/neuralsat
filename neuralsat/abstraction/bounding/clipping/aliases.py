from beartype import beartype
import torch


@beartype
def identical_boxes(inputs):
    # Share unconditional plane storage only when every original input endpoint is exactly identical.
    prototype = next(iter(inputs.values())).lower
    identifiers = []
    for interval in inputs.values():
        for endpoint in (interval.lower, interval.upper):
            _, inverse = torch.unique(endpoint.unsqueeze(-1).flatten(1), dim=0, return_inverse=True)
            identifiers.append(inverse)
    _, groups = torch.unique(torch.stack(identifiers, dim=1), dim=0, return_inverse=True)
    roots = torch.arange(prototype.shape[0], device=prototype.device)
    first = torch.full_like(roots, roots.numel())
    first.scatter_reduce_(0, groups, roots, reduce='amin')
    return first[groups]
