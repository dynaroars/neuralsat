from beartype import beartype
from dataclasses import dataclass
from ..linear.differences import Differences
from ..reduction import Minimum


@beartype
@dataclass(frozen=True)
class GlobalRobustness:
    # Define the directed multiclass quantity through shared differences and minimum operators.
    classes: int
    source: int
    destination: int

    def __post_init__(self) -> None:
        # Validate the class count and distinct source and destination indices.
        if self.classes < 2 or not 0 <= self.source < self.classes or not 0 <= self.destination < self.classes:
            raise ValueError('Class indices must lie within a multiclass score vector.')
        if self.source == self.destination:
            raise ValueError('Source and destination must differ.')

    def relaxation(self) -> tuple[Differences, Differences, Minimum]:
        # Construct source differences, destination differences, and a shared minimum operator.
        return Differences(self.source), Differences(self.destination), Minimum()
