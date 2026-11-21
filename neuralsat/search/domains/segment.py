from dataclasses import dataclass
from beartype import beartype
import torch


@beartype
@dataclass
class Segment:
    # Retain one bounded row range with optional lazily materialized feature storage.
    start: int
    stop: int
    value: torch.Tensor | None = None

    def split(self, rows):
        # Split an oversized row range into views without copying existing feature data.
        return [Segment(start, min(start+rows, self.stop),
                        None if self.value is None else self.value[start-self.start:min(start+rows, self.stop)-self.start])
                for start in range(self.start, self.stop, rows)]

    def widen(self, features, dtype, fill):
        # Allocate only this touched segment when its physical feature width is insufficient.
        if self.value is not None and self.value.shape[1:] == features:
            return
        grown = torch.full((self.stop-self.start, *features), fill, dtype=dtype)
        if self.value is not None:
            grown[tuple(slice(0, size) for size in self.value.shape)] = self.value
        self.value = grown
