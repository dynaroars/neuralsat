from beartype import beartype
from dataclasses import dataclass, field
import torch
from ..slopes.view import SlopeView, materialize


@beartype
@dataclass
class BoundState:
    # Store slope and beta parameters indexed by operator or constraint name.
    slope: dict[str, torch.Tensor | SlopeView] = field(default_factory=dict)
    beta: dict[str, torch.Tensor] = field(default_factory=dict)
    slope_present: dict[str, torch.Tensor] = field(default_factory=dict)
    mining: dict[str, torch.Tensor] = field(default_factory=dict)

    def select(self, indices: torch.Tensor) -> 'BoundState':
        # Duplicate or reorder parent parameters for the selected child batch.
        # For example, indices [2, 2, 0, 0] create two children each from parents 2 and 0.
        return BoundState({name: value.index_select(0, indices).detach().clone() for name, value in self.slope.items()},
                          {name: value.index_select(0, indices).detach().clone() for name, value in self.beta.items()},
                          {name: value.index_select(0, indices).detach().clone() for name, value in self.slope_present.items()},
                          {name: value.index_select(0, indices).detach().clone() for name, value in self.mining.items()})

    def detached(self) -> 'BoundState':
        # Clone the retained parameter state without autograd history.
        return BoundState({name: value.detach().clone() for name, value in self.slope.items()},
                          {name: value.detach().clone() for name, value in self.beta.items()},
                          {name: value.detach().clone() for name, value in self.slope_present.items()},
                          {name: value.detach().clone() for name, value in self.mining.items()})


@beartype
def restore_parameters(target: dict, source: dict, resize: bool = False, present: dict | None = None) -> None:
    # Validate and clone a compatible warm state before child optimization.
    for name in target.keys() & source.keys():
        value = materialize(source[name])
        expected = target[name]
        if value.device != expected.device or value.dtype != expected.dtype:
            raise ValueError('Warm state must match parameter device and dtype.')
        if not torch.isfinite(value).all():
            raise ValueError('Warm parameters must be finite.')
        if resize and value.shape[:-1] == expected.shape[:-1]:
            count = min(value.shape[-1], expected.shape[-1])
            expected[..., :count].copy_(value[..., :count].detach())
            continue
        if value.shape != expected.shape:
            raise ValueError('Warm slope must preserve objective rows, batches, and feature shapes.')
        restored = value.detach().clone()
        if present is not None and name in present:
            mask = present[name].reshape(value.shape[0], *((1,)*(value.ndim-1)))
            restored = torch.where(mask, restored, expected)
        target[name] = restored
