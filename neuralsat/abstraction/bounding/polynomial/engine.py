from beartype import beartype
from dataclasses import dataclass
import torch
from ....settings import DEFAULTS, Settings
from ...constraints.quadratic.graph import extract
from .form import Polynomial
from .paired import coordinates
from .frontier import eliminate


@beartype
@dataclass
class PolynomialResult:
    # Return the paired polynomial bound, its retained form, and intermediate distance limits.
    upper: torch.Tensor
    form: Polynomial
    distance: dict[str, torch.Tensor]


@beartype
def difference_bound(graph, inputs, left, right, epsilon, *, settings: Settings = DEFAULTS, output=None):
    # Propagate a batched paired polynomial through affine and ReLU frontiers of an arbitrary DAG.
    output = graph.nodes[-1].name if output is None else output
    cut = extract(graph, inputs, output, settings.intermediate_chunk_size)
    initial = cut.bounds[0]
    epsilon = torch.as_tensor(epsilon, device=initial.lower.device, dtype=initial.lower.dtype)
    if (epsilon < 0).any():
        raise ValueError('Pair distance must be nonnegative.')
    distances = [torch.minimum(initial.upper-initial.lower, epsilon).flatten(1)]
    for weight, bounds in zip(cut.weights, cut.bounds[1:], strict=True):
        distances.append(torch.minimum(torch.cat(distances, -1) @ weight.abs().T,
                                       (bounds.upper-bounds.lower).flatten(1)))
    middle = torch.cat([coordinates(value)[0] for value in cut.bounds], -1)
    radius = torch.cat([coordinates(value)[1] for value in cut.bounds], -1)
    mean = (left+right) @ cut.output
    difference = ((left-right)/2) @ cut.output
    linear = torch.cat((mean*radius[:, None], difference*torch.cat(distances, -1)[:, None]), -1)
    constant = (mean*middle[:, None]).sum(-1)+((left+right)*cut.offset).sum(-1)
    form = Polynomial(linear, constant, linear.new_zeros(*linear.shape, linear.shape[-1]))
    for index in reversed(range(len(cut.weights))):
        form = eliminate(form, cut, index, distances, settings)
    labels = ('inputs', *(f'activation_{index}' for index in range(len(cut.weights))))
    return PolynomialResult(form.upper(), form, dict(zip(labels, distances, strict=True)))
