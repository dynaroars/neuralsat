from beartype import beartype
import torch
import copy
from .base import Operator
from ..bounding.intervals.bounds import Bounds
from ...settings import DEFAULTS


@beartype
class Affine(Operator):
    # Propagate a fixed affine module through center-radius bounds and vector-Jacobian products.
    def __init__(self, module: torch.nn.Module, absolute: torch.nn.Module | None = None):
        # Freeze copies of the affine map and the map used to propagate interval radii.
        self.module = copy.deepcopy(module).eval().requires_grad_(False)
        self.absolute = None if absolute is None else copy.deepcopy(absolute).eval().requires_grad_(False)

    def interval(self, *inputs: Bounds) -> Bounds:
        # Enclose the fixed affine module over the supplied input intervals.
        centers = tuple((value.lower+value.upper)/2 for value in inputs)
        radii = tuple((value.upper-value.lower)/2 for value in inputs)
        middle = self.module(*centers)
        zero = tuple(torch.zeros_like(value) for value in radii)
        radius = self.__radius(inputs, middle) if self.absolute is None else self.absolute(*radii)-self.absolute(*zero)
        return Bounds(middle-radius, middle+radius)

    def __radius(self, inputs: tuple[Bounds, ...], output: torch.Tensor) -> torch.Tensor:
        # Accumulate absolute Jacobian rows in chunks to handle signed affine maps exactly.
        width = output[0].numel()
        radius = torch.empty_like(output).reshape(output.shape[0], -1)
        for start in range(0, width, DEFAULTS.intermediate_chunk_size):
            count = min(DEFAULTS.intermediate_chunk_size, width-start)
            wedge = output.new_zeros(output.shape[0], count, width)
            rows = torch.arange(count, device=output.device)
            wedge[:, rows, rows+start] = 1
            parents, _ = self.backward(wedge.reshape(output.shape[0], count, *output.shape[1:]), inputs, None)
            terms = [((value.upper-value.lower)[:, None]/2*coefficient.abs()).reshape(output.shape[0], count, -1).sum(-1)
                     for value, coefficient in zip(inputs, parents, strict=True)]
            radius[:, start:start+count] = torch.stack(terms).sum(0)
        return radius.reshape_as(output)

    def backward(self, wedge: torch.Tensor, inputs: tuple[Bounds, ...], slope: torch.Tensor | None) -> tuple[tuple[torch.Tensor | None, ...], torch.Tensor]:
        # Propagate objective coefficients through the fixed affine module and accumulate the affine intercept.
        with torch.enable_grad():
            variables = tuple(torch.zeros_like(value.lower, requires_grad=True) for value in inputs)
            output = self.module(*variables)
            gradients = torch.autograd.grad(output, variables, wedge.transpose(0, 1),
                                            is_grads_batched=True, create_graph=wedge.requires_grad)
        return tuple(value.transpose(0, 1) for value in gradients), (wedge*output.detach()[:, None]).unsqueeze(-1).flatten(2).sum(-1)
