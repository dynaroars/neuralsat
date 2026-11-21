from dataclasses import dataclass
from beartype import beartype
import torch
from ...representation.wedges.state import dense


@beartype
@dataclass(frozen=True)
class Halfspaces:
    # Represent conjunctive affine inequalities over named input roots as Ax+b <= 0.
    wedges: dict[str, torch.Tensor]
    bias: torch.Tensor

    def __post_init__(self):
        # Require finite batched rows with consistent coefficient metadata.
        if self.bias.ndim != 2 or not torch.isfinite(self.bias).all():
            raise ValueError('Halfspace biases must be finite batch-by-row tensors.')
        for value in self.wedges.values():
            if value.shape[:2] != self.bias.shape or value.device != self.bias.device:
                raise ValueError('Halfspace coefficients must share bias batch, rows, and device.')
            if not torch.isfinite(value).all():
                raise ValueError('Halfspace coefficients must be finite.')

    def matrix(self, bounds):
        # Concatenate coefficients in input order and insert zero columns for absent roots.
        unknown = self.wedges.keys()-bounds.keys()
        if unknown:
            raise ValueError(f'Unknown halfspace inputs: {unknown}')
        pieces = []
        for name, interval in bounds.items():
            shape = (self.bias.shape[0], self.bias.shape[1], *interval.lower.shape[1:])
            value = self.wedges.get(name)
            if value is None:
                value = self.bias.new_zeros(shape)
            if tuple(value.shape) != shape or interval.lower.shape[0] != self.bias.shape[0]:
                raise ValueError('Halfspace features must match the input box.')
            pieces.append(value.unsqueeze(-1).flatten(2))
        return torch.cat(pieces, dim=-1)

    def select(self, indices):
        # Select halfspaces in the same order as queued subproblems.
        return Halfspaces({name: value.index_select(0, indices) for name, value in self.wedges.items()},
                          self.bias.index_select(0, indices))


@beartype
def endpoints(bounds):
    # Flatten named input intervals without changing their insertion order.
    return tuple(torch.cat([getattr(value, side).unsqueeze(-1).flatten(1) for value in bounds.values()], dim=1)
                 for side in ('lower', 'upper'))


@beartype
def objective_matrix(wedges, bounds):
    # Materialize registered wedges and concatenate all roots with missing coefficients set to zero.
    materialized = {name: dense(value) for name, value in wedges.items()}
    prototype = next(iter(materialized.values()))
    pieces = []
    for name, interval in bounds.items():
        shape = (*prototype.shape[:2], *interval.lower.shape[1:])
        value = materialized.get(name)
        if value is None:
            value = prototype.new_zeros(shape)
        if tuple(value.shape) != shape:
            raise ValueError('Objective features must match the input box.')
        pieces.append(value.unsqueeze(-1).flatten(2))
    if materialized.keys()-bounds.keys():
        raise ValueError('Objective references an unknown input.')
    return torch.cat(pieces, dim=-1)
