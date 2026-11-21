from dataclasses import dataclass
from beartype import beartype
import torch


@beartype
@dataclass(frozen=True)
class Incidence:
    # Cache the sparse mapping from cut multipliers to one graph node's coefficients.
    name: str
    shape: tuple[int, ...]
    sources: torch.Tensor
    destinations: torch.Tensor
    coefficients: torch.Tensor

    def evaluate(self, multiplier):
        # Scatter differentiable weighted literals without rescanning unrelated graph nodes.
        batch, rows = multiplier.shape[:2]
        size = torch.Size(self.shape).numel()
        values = multiplier.flatten().index_select(0, self.sources)*self.coefficients
        result = values.new_zeros(batch*rows*size)
        return result.index_add(0, self.destinations, values).reshape(batch, rows, *self.shape)


@beartype
def prepare(data, names, shapes):
    # Index active literals once before repeated bound optimization and backward passes.
    coefficient = data['coefficient']
    occupied = (coefficient != 0) & data['active'][..., None]
    positions = occupied.flatten().nonzero().flatten()
    nodes = data['node'].flatten().index_select(0, positions)
    capacity, width = coefficient.shape[-2:]
    result = []
    for node in nodes.unique().tolist():
        if not 0 <= node < len(names):
            raise ValueError('Active cut literals must reference a declared graph node.')
        selected = positions[nodes == node]
        size = torch.Size(shapes[node]).numel()
        coordinates = data['coordinate'].flatten().index_select(0, selected)
        if bool(((coordinates < 0) | (coordinates >= size)).any()):
            raise ValueError('Active cut coordinates must lie within their graph node.')
        destinations = (selected//(capacity*width))*size+coordinates
        values = coefficient.flatten().index_select(0, selected)
        result.append(Incidence(names[node], shapes[node], selected//width, destinations, values))
    return tuple(result)
