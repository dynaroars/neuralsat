from dataclasses import dataclass
from beartype import beartype
import torch


@beartype
@dataclass(frozen=True)
class ClassDifferenceRows:
    # Describe class-difference objective rows without materializing a quadratic-size batch identity.
    shape: tuple[int, ...]
    source: int
    destination: int
    chunk: int

    def chunks(self, reference, chunk=None):
        # Generate a bounded number of output rows at a time on the model's device.
        chunk = self.chunk if chunk is None else chunk
        count = reference[0].numel()//self.shape[-1]
        for start in range(0, count, chunk):
            size = min(chunk, count-start)
            coefficients = reference.new_zeros(1, size, count, self.shape[-1])
            rows = torch.arange(size, device=reference.device)
            coefficients[0, rows, rows+start, self.source] = 1
            coefficients[0, rows, rows+start, self.destination] = -1
            yield coefficients.reshape(1, size, *self.shape)
