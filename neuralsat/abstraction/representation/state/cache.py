from dataclasses import dataclass, field
from beartype import beartype
import torch
from ...bounding.intervals.bounds import Bounds
from .relaxation import BoundState
from ..wedges.state import dense, detach


@beartype
@dataclass
class BoundCache:
    # Retain intermediate intervals and objective-specific relaxation parameters across branches.
    tensors: dict = field(default_factory=dict)
    resources: dict = field(default_factory=dict)

    def interval(self, name, value):
        # Intersect a newly computed interval with the inherited parent enclosure.
        lower = torch.maximum(value.lower, self.tensors.get(('lower', name), value.lower))
        upper = torch.minimum(value.upper, self.tensors.get(('upper', name), value.upper))
        valid = lower <= upper
        empty = ~valid.reshape(valid.shape[0], -1).all(1)
        self.tensors['infeasible',] = self.tensors.get(('infeasible',), torch.zeros_like(empty)) | empty
        return Bounds(torch.where(valid, lower, value.lower), torch.where(valid, upper, value.upper))

    def restore(self, name):
        # Restore inherited endpoints while marking contradictory coordinates as empty search domains.
        lower, upper = self.tensors['lower', name], self.tensors['upper', name]
        valid = lower <= upper
        empty = ~valid.reshape(valid.shape[0], -1).all(1)
        self.tensors['infeasible',] = self.tensors.get(('infeasible',), torch.zeros_like(empty)) | empty
        return Bounds(torch.minimum(lower, upper), torch.maximum(lower, upper))

    def retain_intervals(self, values):
        # Save detached intermediate bounds for child refinement and branching scores.
        for name, value in values.items():
            self.tensors['lower', name] = value.lower.detach()
            self.tensors['upper', name] = value.upper.detach()

    def state(self, objective):
        # Recover the relaxation parameters associated with one stable objective chunk.
        marker = ('optimized', objective)
        if marker not in self.tensors:
            return None
        return BoundState(**{field: {key[2]: value for key, value in self.tensors.items()
                                    if key[:2] == (field, objective)} for field in ('slope', 'beta', 'slope_present', 'mining')})

    def retain(self, objective, optimized, wedges=False, scale=None):
        # Save the best slopes and multipliers together with optional dense branching wedges.
        self.tensors['optimized', objective] = optimized.result.lower.new_ones((optimized.result.lower.shape[0], 1))
        self.tensors['certified', objective] = optimized.lower.detach()
        for field in ('slope', 'beta', 'mining'):
            for name, value in getattr(optimized.state, field).items():
                self.tensors[field, objective, name] = value.detach()
                if field == 'slope':
                    self.tensors['slope_present', objective, name] = torch.ones(value.shape[0], device=value.device, dtype=torch.bool)
        if wedges:
            for name, value in (optimized.result.wedges | optimized.result.input_wedges).items():
                coefficient = dense(detach(value))
                if scale is not None:
                    coefficient = coefficient/scale.reshape(*scale.shape, *((1,)*(coefficient.ndim-2)))
                self.tensors['wedge', objective, name] = coefficient
