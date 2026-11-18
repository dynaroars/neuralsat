from dataclasses import dataclass
from beartype import beartype
import torch
from .graph import CutGraph


@beartype
@dataclass(frozen=True)
class PairedGeometry:
    # Express both executions with normalized mean and difference coordinates on each graph frontier.
    graph: CutGraph
    middle: tuple[torch.Tensor, ...]
    radius: tuple[torch.Tensor, ...]
    distance: tuple[torch.Tensor, ...]
    left: tuple[torch.Tensor, ...]
    right: tuple[torch.Tensor, ...]
    pre_middle: tuple[torch.Tensor, ...]

    @classmethod
    def build(cls, graph: CutGraph, cap: torch.Tensor):
        # Bound activation differences through every affine frontier before normalizing paired coordinates.
        middle = tuple((value.lower[0]+value.upper[0])/2 for value in graph.bounds)
        radius = tuple((value.upper[0]-value.lower[0])/2 for value in graph.bounds)
        distances = [torch.minimum(cap.flatten(), 2*radius[0])]
        left, right, centers = [], [], []
        for index, (weight, bias) in enumerate(zip(graph.weights, graph.biases, strict=True)):
            previous = torch.cat(distances)
            distances.append(torch.minimum(weight.abs() @ previous, 2*radius[index+1]))
            a, b = paired_map(weight, radius[:index+1], tuple(distances[:index+1]))
            left.append(a)
            right.append(b)
            centers.append(weight @ torch.cat(middle[:index+1])+bias)
        return cls(graph, middle, radius, tuple(distances), tuple(left), tuple(right), tuple(centers))


@beartype
def paired_map(weight: torch.Tensor, radius: tuple[torch.Tensor, ...], distance: tuple[torch.Tensor, ...]):
    # Map normalized mean and difference blocks to each execution's affine coefficients.
    widths = [value.numel() for value in radius]
    parts = weight.split(widths, -1)
    left = torch.cat([torch.cat((part*r, part*d/2), -1) for part, r, d in zip(parts, radius, distance, strict=True)], -1)
    right = torch.cat([torch.cat((part*r, -part*d/2), -1) for part, r, d in zip(parts, radius, distance, strict=True)], -1)
    return left, right
