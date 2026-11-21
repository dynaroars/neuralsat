from beartype import beartype
import torch
from ...representation.state.result import retained
from ...representation.state.relaxation import BoundState
from ..optimization.engine import OptimizedBound


@beartype
def select(base, candidate):
    # Retain stronger whole-domain claims together with their matching slopes and multipliers.
    improved = candidate.lower > base.lower
    for field in ('wedges', 'input_wedges'):
        first, second = getattr(base.result, field), getattr(candidate.result, field)
        for name in second.keys()-first.keys():
            first[name] = torch.zeros_like(second[name])
        for name in first.keys()-second.keys():
            second[name] = torch.zeros_like(first[name])
    result = retained(candidate.result, base.result, improved)
    state = BoundState()
    for field in ('slope', 'beta'):
        left, right = getattr(base.state, field), getattr(candidate.state, field)
        target = getattr(state, field)
        for name in left.keys() | right.keys():
            value = right.get(name, left.get(name))
            previous = left.get(name, torch.zeros_like(value))
            current = right.get(name, torch.zeros_like(previous) if field == 'beta' else previous)
            mask = improved.reshape(*improved.shape, *((1,)*(value.ndim-2)))
            target[name] = torch.where(mask, current, previous).detach()
    history = base.history+tuple(torch.maximum(base.lower, value) for value in candidate.history)
    return OptimizedBound(result, state, history, torch.maximum(base.lower, candidate.lower))
