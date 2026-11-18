from dataclasses import dataclass


@dataclass(frozen=True)
class UpperTarget:
    # Compare retained upper bounds with an explicit strict stopping target.
    value: float
    floor: float

    def __call__(self, lower):
        # Recover upper bounds from negated lower objectives and test the strict target condition.
        return bool(((-lower).clamp(min=self.floor) < self.value).all())
