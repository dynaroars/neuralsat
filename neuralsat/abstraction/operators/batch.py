from beartype import beartype
import torch
from .base import Operator
from ..bounding.intervals.bounds import Bounds
from ..representation.wedges.batch import merge, restore


@beartype
class BatchLift(Operator):
    # Keep model samples separate from verification subproblems during operator propagation.
    def __init__(self, operator: Operator):
        # Bind the operator whose model batch will be lifted into verification subproblems.
        self.operator = operator

    def interval(self, *inputs: Bounds) -> Bounds:
        # Merge both batch axes for propagation and then restore their separate dimensions.
        batch, size = inputs[0].lower.shape[:2]
        result = self.operator.interval(*self.__inputs(inputs))
        return Bounds.from_validated(result.lower.reshape(batch, size, *result.lower.shape[1:]),
                      result.upper.reshape(batch, size, *result.upper.shape[1:]))

    def initialize_slope(self, inputs: tuple[Bounds, ...], rows: int) -> torch.Tensor | None:
        # Initialize relaxation parameters on merged batches and restore their model-batch axis.
        batch, size = inputs[0].lower.shape[:2]
        return restore(self.operator.initialize_slope(self.__inputs(inputs), rows), batch, size)

    def project_slope(self, slope: torch.Tensor) -> None:
        # Project parameters in the wrapped operator's layout before restoring both batch axes.
        batch, _, size = slope.shape[:3]
        value = merge(slope).clone()
        self.operator.project_slope(value)
        slope.copy_(restore(value, batch, size))

    def refinement_inputs(self, parents: tuple[str, ...]) -> tuple[str, ...]:
        # Request the same preactivation refinements as the wrapped operator.
        return self.operator.refinement_inputs(parents)

    def branch_inputs(self, parents: tuple[str, ...]) -> tuple[str, ...]:
        # Preserve the wrapped operator's activation split locations.
        return self.operator.branch_inputs(parents)

    def branch_scores(self, value, wedges, bias, mask=None):
        # Score both reference candidate families while preserving the model-sample batch axis.
        batch, size = value.lower.shape[:2]
        active = None if mask is None else mask[:, None].expand(-1, size, -1).flatten(0, 1)
        scores, point = self.operator.branch_scores(self.__inputs((value,))[0], [merge(wedge) for wedge in wedges],
                                                   bias.flatten(0, 1), active)
        return tuple(score.reshape(batch, size, *score.shape[1:]) for score in scores), point.reshape(batch, size, *point.shape[1:])

    def backward(self, wedge, inputs, slope):
        # Propagate merged coefficients and sum model-sample intercepts within each subproblem.
        from ..representation.wedges.dispatch import propagate
        batch, size = inputs[0].lower.shape[:2]
        parents, bias = propagate(merge(wedge), self.operator, self.__inputs(inputs), None if slope is None else merge(slope))
        return tuple(restore(value, batch, size) for value in parents), bias.reshape(batch, size, -1).sum(1)

    def sparse_backward(self, wedge, inputs, slope):
        # Reuse the batch-aware propagation path for sparse coefficients.
        return self.backward(wedge, inputs, slope)

    def __inputs(self, inputs: tuple[Bounds, ...]) -> tuple[Bounds, ...]:
        # Fold the verification and model batch axes after validating their compatibility.
        shape = inputs[0].lower.shape[:2]
        if any(value.lower.shape[:2] != shape for value in inputs):
            raise ValueError('Lifted operations require matching verification and model batch dimensions.')
        return tuple(Bounds.from_validated(value.lower.flatten(0, 1), value.upper.flatten(0, 1)) for value in inputs)


@beartype
class Samplewise(torch.nn.Module):
    # Apply a concrete module independently across an outer batch axis.
    def __init__(self, module: torch.nn.Module):
        # Bind the concrete module to apply independently to each outer-batch entry.
        super().__init__()
        self.module = module

    def forward(self, *values: torch.Tensor) -> torch.Tensor:
        # Vectorize concrete module execution over the outer verification axis.
        return torch.vmap(self.module)(*values)
