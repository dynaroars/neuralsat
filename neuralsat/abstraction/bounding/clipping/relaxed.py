from dataclasses import dataclass
from beartype import beartype
import torch
from ..intervals.bounds import Bounds
from .halfspaces import Halfspaces, endpoints


@beartype
@dataclass(frozen=True)
class ClipResult:
    # Retain valid input boxes and a separate mask for infeasible subproblems.
    inputs: dict[str, Bounds]
    infeasible: torch.Tensor


@beartype
def clip_inputs(inputs: dict[str, Bounds], halfspaces: Halfspaces, *, iterations: int, row_chunk: int) -> ClipResult:
    # Propagate halfspace inequalities into input endpoints with batched parallel coordinate updates.
    if iterations < 0 or row_chunk <= 0:
        raise ValueError('Clipping requires nonnegative iterations and positive row chunks.')
    original_lower, original_upper = endpoints(inputs)
    matrix = halfspaces.matrix(inputs)
    lower, upper = original_lower.clone(), original_upper.clone()
    empty = torch.zeros(lower.shape[0], dtype=torch.bool, device=lower.device)
    for _ in range(iterations):
        next_lower, next_upper = lower.clone(), upper.clone()
        for start in range(0, matrix.shape[1], row_chunk):
            coefficient = matrix[:, start:start+row_chunk]
            bias = halfspaces.bias[:, start:start+row_chunk]
            terms = coefficient.clamp(min=0)*lower[:, None]+coefficient.clamp(max=0)*upper[:, None]
            minimum = terms.sum(-1)+bias
            empty |= (minimum > 0).any(1)
            remainder = minimum[:, :, None]-terms
            safe = torch.where(coefficient != 0, coefficient, torch.ones_like(coefficient))
            candidates = -remainder/safe
            lower_candidates = torch.where(coefficient < 0, candidates, -torch.inf).amax(1)
            upper_candidates = torch.where(coefficient > 0, candidates, torch.inf).amin(1)
            next_lower = torch.maximum(next_lower, lower_candidates)
            next_upper = torch.minimum(next_upper, upper_candidates)
        empty |= (next_lower > next_upper).any(1)
        lower = torch.where(empty[:, None], original_lower, next_lower)
        upper = torch.where(empty[:, None], original_upper, next_upper)
    restored, offset = {}, 0
    for name, interval in inputs.items():
        count = interval.lower[0].numel()
        restored[name] = Bounds.from_validated(lower[:, offset:offset+count].reshape_as(interval.lower),
                                              upper[:, offset:offset+count].reshape_as(interval.upper))
        offset += count
    return ClipResult(restored, empty)
