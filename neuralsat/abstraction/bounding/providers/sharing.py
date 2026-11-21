from beartype import beartype
import torch
from ..intervals.bounds import Bounds
from .selection import shareable


@beartype
def identical(bounds, domain):
    # Require equivalent initial graph enclosures under a domain with batch-invariant semantics.
    return (next(iter(bounds.values())).lower.shape[0] > 1 and shareable(domain)
            and all(torch.equal(value.lower, value.lower[:1].expand_as(value.lower))
                    and torch.equal(value.upper, value.upper[:1].expand_as(value.upper))
                    for value in bounds.values()))


@beartype
def intersect(bounds):
    # Publish detached common enclosures without exchanging gradients or mutating row-local intervals.
    result = {}
    for name, value in bounds.items():
        lower = value.lower.detach().amax(0, keepdim=True)
        upper = value.upper.detach().amin(0, keepdim=True)
        valid = torch.isfinite(lower) & torch.isfinite(upper) & (lower <= upper)
        result[name] = Bounds.from_validated(torch.where(valid, lower, value.lower.detach()).clone(),
                                             torch.where(valid, upper, value.upper.detach()).clone())
    return result
