from dataclasses import dataclass
from beartype import beartype
import torch
from ...bounding.intervals.bounds import Bounds
from ...bounding.intervals.propagation import propagate
from ...bounding.relational.blocks import role, affine


@beartype
@dataclass(frozen=True)
class CutGraph:
    # Retain affine maps between input and ReLU frontiers, including their offsets.
    weights: tuple[torch.Tensor, ...]
    biases: tuple[torch.Tensor, ...]
    bounds: tuple[Bounds, ...]
    preactivation: tuple[Bounds, ...]
    output: torch.Tensor
    offset: torch.Tensor

    def to(self, dtype: torch.dtype):
        # Convert affine coefficients and interval geometry together to the quadratic working precision.
        return CutGraph(tuple(value.to(dtype=dtype) for value in self.weights),
                        tuple(value.to(dtype=dtype) for value in self.biases),
                        tuple(Bounds(value.lower.to(dtype=dtype), value.upper.to(dtype=dtype)) for value in self.bounds),
                        tuple(Bounds(value.lower.to(dtype=dtype), value.upper.to(dtype=dtype)) for value in self.preactivation),
                        self.output.to(dtype=dtype), self.offset.to(dtype=dtype))


@beartype
def extract(graph, inputs, output: str, chunk: int) -> CutGraph:
    # Cut every ReLU in an affine DAG while preserving all preceding residual dependencies.
    roles = {node.name: role(node.operator) for node in graph.nodes}
    values = propagate(graph, inputs)
    frontier = list(graph.inputs)
    weights, biases, bounds, preactivation = [], [], [], []
    initial = Bounds(torch.cat([inputs[name].lower.flatten(1) for name in frontier], -1),
                     torch.cat([inputs[name].upper.flatten(1) for name in frontier], -1))
    bounds.append(initial)
    for node in graph.nodes:
        if roles[node.name] != 'relu':
            continue
        parent = node.parents[0]
        weight, bias = __map(graph, values, parent, frontier, chunk)
        weights.append(weight)
        biases.append(bias)
        preactivation.append(Bounds(values[parent].lower.flatten(1), values[parent].upper.flatten(1)))
        bounds.append(Bounds(values[node.name].lower.flatten(1), values[node.name].upper.flatten(1)))
        frontier.append(node.name)
    weight, bias = __map(graph, values, output, frontier, chunk)
    return CutGraph(tuple(weights), tuple(biases), tuple(bounds), tuple(preactivation), weight, bias)


@beartype
def __map(graph, values, output, frontier, chunk: int):
    # Recover affine rows in bounded-size chunks instead of allocating a full identity matrix.
    reference = values[output].lower
    width = reference[0].numel()
    weights, offsets = [], []
    for start in range(0, width, chunk):
        count = min(chunk, width-start)
        coefficient = reference.new_zeros(1, count, width)
        rows = torch.arange(count, device=reference.device)
        coefficient[0, rows, rows+start] = 1
        weight, offset = affine(graph, values, {output: coefficient.reshape(1, count, *reference.shape[1:])}, frontier)
        weights.append(weight[0])
        offsets.append(offset[0])
    return torch.cat(weights), torch.cat(offsets)
