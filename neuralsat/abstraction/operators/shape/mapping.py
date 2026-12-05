from beartype import beartype
import torch
from ..affine import Affine
from ...bounding.intervals.bounds import Bounds


@beartype
class ShapeMap(Affine):
    # Propagate coordinate-only tensor rearrangements without reconstructing interval endpoints arithmetically.
    def __init__(self, module: torch.nn.Module) -> None:
        # Store a map that only selects or copies coordinates and never combines their values arithmetically.
        super().__init__(module)

    def interval(self, *inputs: Bounds) -> Bounds:
        # Apply the same coordinate map to both endpoints while inheriting affine coefficient propagation.
        return Bounds(self.module(*(value.lower for value in inputs)),
                      self.module(*(value.upper for value in inputs)))
