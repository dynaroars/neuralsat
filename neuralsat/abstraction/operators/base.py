from ..representation.wedges.sparse import SparseWedge
from beartype import beartype
from abc import ABC, abstractmethod
import torch
from ..bounding.intervals.bounds import Bounds


@beartype
class Operator(ABC):
    # Define the shared interval, backward, sparse, and parameter-projection contracts.
    @abstractmethod
    def interval(self, *inputs: Bounds) -> Bounds:
        # Require each operator to implement interval propagation.
        raise NotImplementedError

    @abstractmethod
    def backward(self, wedge: torch.Tensor, inputs: tuple[Bounds, ...], slope: torch.Tensor | None) -> tuple[tuple[torch.Tensor | None, ...], torch.Tensor]:
        # Require each operator to propagate affine coefficients and its intercept contribution.
        raise NotImplementedError

    def initialize_slope(self, inputs: tuple[Bounds, ...], rows: int) -> torch.Tensor | None:
        # Return no trainable relaxation parameters unless an operator overrides this contract.
        return None

    def refinement_inputs(self, parents: tuple[str, ...]) -> tuple[str, ...]:
        # Request no intermediate refinement unless an operator overrides this contract.
        return ()

    def branch_inputs(self, parents: tuple[str, ...]) -> tuple[str, ...]:
        # Expose no activation split locations unless the operator supplies a branching rule.
        return ()

    def branch_scores(self, value, wedges, bias, mask=None):
        # Require split-capable operators to score candidate coordinates from cached wedges.
        raise NotImplementedError

    def project_slope(self, slope: torch.Tensor) -> None:
        # Clamp the default relaxation parameters to the unit interval.
        slope.clamp_(0, 1)

    def sparse_backward(self, wedge: SparseWedge, inputs: tuple[Bounds, ...], slope: torch.Tensor | None) -> tuple[tuple[torch.Tensor | SparseWedge | None, ...], torch.Tensor]:
        # Fall back to dense coefficient propagation when no specialized sparse rule is supplied.
        return self.backward(wedge.dense(), inputs, slope)
