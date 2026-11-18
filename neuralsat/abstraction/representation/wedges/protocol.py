from typing import Protocol, runtime_checkable
import torch


@runtime_checkable
class Wedge(Protocol):
    # Define the coefficient operations required by representation-independent bound propagation.
    # Return the represented tensor dimensions without materializing its values.
    @property
    def shape(self) -> tuple[int, ...]: ...

    # Allocate a zero tensor matching the coefficient representation's device and dtype.
    def new_zeros(self, shape: tuple[int, ...]) -> torch.Tensor: ...

    # Combine coefficient contributions reaching the same graph node.
    def __add__(self, other): ...
