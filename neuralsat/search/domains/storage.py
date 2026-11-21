from beartype import beartype
import torch
from .batch import DomainBatch
from .column import Column
from .columns import layout
from .encoding import encode
from .schema import prepare
from .transfer import gather


@beartype
class DomainStorage:
    # Store pending domains in bounded pageable segments without relocating the existing cover.
    def __init__(self, root, settings):
        # Bind the root schema and lazily append its occupied rows.
        self.settings = settings
        self.device = root.tensors['bound',].device
        self.size = self.serial = 0
        self.order = Column((), torch.long, 0, settings)
        self.columns = {key: Column(value.shape[1:], value.dtype, layout(key)[1], settings)
                        for key, value in root.tensors.items()}
        self.append(root)

    @property
    def capacity(self):
        # Report occupied row capacity without reserving a duplicate full-frontier allocation.
        return self.size

    def append(self, batch):
        # Append aligned segments after validating all schema changes together.
        self.columns = prepare(self.columns, batch, self.settings, self.size)
        for key, column in self.columns.items():
            value = batch.tensors.get(key)
            value = None if value is None else encode(key, value.detach(), self.settings)
            column.append(value, len(batch))
        self.order.append(torch.arange(self.serial, self.serial+len(batch)), len(batch))
        self.serial += len(batch)
        self.size += len(batch)

    def values(self, key):
        # Materialize one occupied host column for scheduling or covering-bound reductions.
        return self.columns[key].materialize()

    def select(self, indices):
        # Gather only selected state using bounded pinned staging buffers.
        return DomainBatch({key: gather(column, indices, self.device, self.settings)
                            for key, column in self.columns.items()})

    def replace(self, indices, children):
        # Preserve the parent cover until children are appended and compact only removed rows.
        indices = torch.as_tensor(indices, device='cpu', dtype=torch.long).reshape(-1)
        if indices.unique().numel() != indices.numel() or bool(((indices < 0) | (indices >= self.size)).any()):
            raise IndexError('Replacement requires distinct valid parent rows.')
        self.append(children)
        new_size = self.size-indices.numel()
        holes = indices[indices < new_size]
        tail = torch.arange(new_size, self.size)
        tail = tail[~torch.isin(tail, indices)]
        for column in (*self.columns.values(), self.order):
            limit = column.row_limit(self.settings.domain_transfer_bytes)
            for start in range(0, holes.numel(), limit):
                column.write(holes[start:start+limit], column.read(tail[start:start+limit]))
            column.truncate(new_size)
        self.size = new_size

    def __len__(self):
        # Return the number of pending or terminal regions covering the root domain.
        return self.size
