from beartype import beartype
from dataclasses import dataclass
import torch
from typing import Protocol, runtime_checkable


@runtime_checkable
class Condition(Protocol):
    # Define the affine terms and right-hand sides required by a shared inequality constraint.
    # Return the identifier used to bind this constraint's multipliers.
    @property
    def name(self) -> str: ...

    # Return the graph node names referenced by this inequality.
    @property
    def nodes(self) -> tuple[str, ...]: ...

    # Return the inequality limits used by the shared bound optimizer.
    @property
    def rhs(self) -> torch.Tensor: ...

    # Convert nonnegative inequality multipliers into node-affine terms and an intercept.
    def terms(self, multiplier: torch.Tensor) -> tuple[dict[str, torch.Tensor], torch.Tensor]: ...


@beartype
@dataclass(frozen=True)
class Constraint:
    # Represent a node-linear inequality for nonnegative Lagrangian multipliers.
    name: str
    coefficients: dict[str, torch.Tensor]
    rhs: torch.Tensor

    @property
    def nodes(self) -> tuple[str, ...]:
        # Return the graph node names referenced by this inequality.
        return tuple(self.coefficients)

    def terms(self, multiplier: torch.Tensor) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        # Add nonnegative multiples of g(z) <= 0 to a minimization objective.
        terms = {name: torch.einsum('bqr,br...->bq...', multiplier, value)
                 for name, value in self.coefficients.items()}
        return terms, -(multiplier * self.rhs[:, None]).sum(-1)
