from functools import singledispatch
from beartype import beartype
import torch


@beartype
class SlopeView:
    # Reference shared parameter rows without expanding their complete source-feature tensors.
    def __init__(self, bank: torch.Tensor, rows: torch.Tensor):
        # Validate row-selection metadata while preserving the original differentiable parameter bank.
        if bank.ndim < 2 or rows.ndim != 1 or rows.dtype != torch.long or rows.device != bank.device:
            raise ValueError('Shared slope views require a batched bank and device-aligned integer rows.')
        self.bank, self.rows = bank, rows

    @property
    def shape(self):
        # Expose the selected objective shape without allocating its expanded coefficients.
        return (self.bank.shape[0], self.rows.numel(), *self.bank.shape[2:])

    @property
    def device(self):
        # Preserve the backing parameter bank's device for state compatibility checks.
        return self.bank.device

    @property
    def dtype(self):
        # Preserve the backing parameter bank's dtype for state compatibility checks.
        return self.bank.dtype

    def detach(self):
        # Release gradient history while retaining the compact parameter-row representation.
        return SlopeView(self.bank.detach(), self.rows)

    def clone(self):
        # Copy the compact bank and its row map without expanding repeated rows.
        return SlopeView(self.bank.clone(), self.rows.clone())

    def index_select(self, dimension, indices):
        # Select state batches or features while keeping objective-row selection lazy.
        dimension = dimension+len(self.shape) if dimension < 0 else dimension
        if dimension == 1:
            return SlopeView(self.bank, self.rows.index_select(0, indices))
        return SlopeView(self.bank.index_select(dimension, indices), self.rows)


@singledispatch
@beartype
def materialize(value):
    # Preserve ordinary tensor parameters and absent relaxation parameters unchanged.
    return value


@materialize.register(SlopeView)
@beartype
def selected(value):
    # Expand shared objective rows only for operators that require a dense parameter tensor.
    return value.bank.index_select(1, value.rows)


@singledispatch
@beartype
def gather(value, coordinates):
    # Require a registered parameter representation for direct logical-coordinate gathering.
    raise TypeError(f'No slope gather implementation for {type(value).__name__}.')


@gather.register(SlopeView)
@beartype
def gather_rows(value, coordinates):
    # Gather local source coordinates from selected rows without expanding complete objective-feature tensors.
    batch, rows = coordinates.shape[:2]
    axes = (1,)*(coordinates.ndim-2)
    batches = torch.arange(batch, device=value.device).reshape(batch, 1, *axes)
    return value.bank.flatten(2)[batches, value.rows.reshape(1, rows, *axes), coordinates]
