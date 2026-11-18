from beartype import beartype
import torch
from ..base import Operator
from ...bounding.intervals.bounds import Bounds


@beartype
class Differences(Operator):
    # Represent selected-class score gaps without constructing a dense class-pair matrix.
    def __init__(self, pivot: int):
        # Select the class whose score is compared with every remaining class.
        if type(pivot) is not int or pivot < 0:
            raise ValueError('The pivot must be a nonnegative integer.')
        self.pivot = pivot

    def interval(self, value: Bounds) -> Bounds:
        # Enclose selected-class score gaps over the supplied input intervals.
        lower, upper = value.lower, value.upper
        if lower.ndim < 2 or lower.shape[-1] < 2 or self.pivot >= lower.shape[-1]:
            raise ValueError('Differences requires a valid pivot and at least two final-axis entries.')
        return Bounds(lower[..., self.pivot, None] - self.__others(upper),
                      upper[..., self.pivot, None] - self.__others(lower))

    def backward(self, wedge: torch.Tensor, inputs: tuple[Bounds, ...], slope: torch.Tensor | None):
        # Propagate objective coefficients through selected-class score gaps and accumulate the affine intercept.
        parent = torch.cat((-wedge[..., :self.pivot], wedge.sum(-1, keepdim=True),
                            -wedge[..., self.pivot:]), dim=-1)
        return (parent,), wedge.new_zeros(wedge.shape[:2])

    def __others(self, value: torch.Tensor) -> torch.Tensor:
        # Select every class index except the designated source class.
        return torch.cat((value[..., :self.pivot], value[..., self.pivot + 1:]), dim=-1)
