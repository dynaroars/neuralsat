from beartype import beartype
import torch
from .batch import DomainBatch
from .columns import layout, extend
from .encoding import encode


@beartype
class DomainStorage:
    # Store the pending cover in reusable host tensor slabs and transfer only selected batches.
    def __init__(self, root, settings):
        # Allocate typed storage using the root schema and configured capacity growth.
        self.settings = settings
        self.device = root.tensors['bound',].device
        self.size = 0
        self.capacity = max(settings.domain_initial_capacity, len(root))
        self.serial = 0
        self.order = torch.empty(self.capacity, dtype=torch.long)
        self.columns = {key: self.__allocate(value) for key, value in root.tensors.items()}
        self.append(root)

    def __allocate(self, value):
        # Allocate one pinned host column without changing its dtype or feature dimensions.
        return torch.empty((self.capacity, *value.shape[1:]), dtype=value.dtype,
                           device='cpu', pin_memory=self.settings.domain_pin_memory and self.device.type == 'cuda')

    def append(self, batch):
        # Append all aligned fields after validating their schema and extending capacity together.
        self.__schema(batch)
        needed = self.size + len(batch)
        if needed > self.capacity:
            self.capacity = max(needed, self.capacity * self.settings.domain_growth_factor)
            order = torch.empty(self.capacity, dtype=torch.long)
            order[:self.size].copy_(self.order[:self.size])
            self.order = order
            for key, value in self.columns.items():
                column = self.__allocate(value)
                column[:self.size].copy_(value[:self.size])
                self.columns[key] = column
        for key, column in self.columns.items():
            target = column[self.size:needed]
            _, fill = layout(key)
            target.fill_(fill)
            if key in batch.tensors:
                value = batch.tensors[key]
                target[tuple(slice(0, size) for size in value.shape)].copy_(encode(key, value.detach(), self.settings), non_blocking=True)
        if self.device.type == 'cuda':
            torch.cuda.current_stream(self.device).synchronize()
        self.order[self.size:needed] = torch.arange(self.serial, self.serial + len(batch))
        self.serial += len(batch)
        self.size = needed

    def __schema(self, batch):
        # Grow extensible columns and initialize new relaxation fields without renumbering decisions.
        columns = dict(self.columns)
        missing = set(columns)-set(batch.tensors)
        if any(key[0] != 'cache' or key[1] not in ('slope', 'slope_present', 'beta', 'wedge', 'optimized') for key in missing):
            raise ValueError('A domain batch is missing required state fields.')
        for key, value in batch.tensors.items():
            if value.shape[0] != len(batch):
                raise ValueError('Every domain field must share its verification batch size.')
            axis, fill = layout(key)
            if key not in columns:
                if key[:1] != ('cache',) or key[1] not in ('slope', 'slope_present', 'beta', 'wedge', 'optimized'):
                    raise ValueError(f'Unexpected domain schema change: {key}')
                columns[key] = self.__allocate(value).fill_(fill)
                continue
            previous = columns[key]
            if value.dtype != previous.dtype or value.ndim != previous.ndim:
                raise ValueError(f'Incompatible domain field: {key}')
            changing = None if axis is None else axis % value.ndim
            if any(value.shape[dimension] != previous.shape[dimension]
                   for dimension in range(1, value.ndim) if dimension != changing):
                raise ValueError(f'Fixed domain feature dimensions changed: {key}')
            if changing is not None and value.shape[changing] > previous.shape[changing]:
                shape = list(previous.shape)
                shape[changing] = max(value.shape[changing], previous.shape[changing]*self.settings.domain_growth_factor)
                grown = torch.full(shape, fill, dtype=previous.dtype, device='cpu', pin_memory=previous.is_pinned())
                grown[tuple(slice(0, size) for size in previous.shape)] = previous
                columns[key] = grown
        self.columns = columns

    def values(self, key):
        # Return the occupied portion of one host column for scheduling or cover reduction.
        return self.columns[key][:self.size]

    def select(self, indices):
        # Transfer selected domains and every associated cache entry to the execution device.
        return DomainBatch({key: self.__gather(value, indices) for key, value in self.columns.items()})

    def __gather(self, value, indices):
        # Gather into pinned staging memory so selected state can transfer asynchronously.
        selected = torch.empty((indices.numel(), *value.shape[1:]), dtype=value.dtype, device='cpu',
                               pin_memory=self.settings.domain_pin_memory and self.device.type == 'cuda')
        torch.index_select(value[:self.size], 0, indices, out=selected)
        return selected.to(self.device, non_blocking=True)

    def replace(self, indices, children):
        # Commit a child batch only after its bounds are ready, preserving the parent cover until then.
        self.append(children)
        count = indices.numel()
        new_size = self.size - count
        holes = indices[indices < new_size]
        tail = torch.arange(new_size, self.size)
        tail = tail[~torch.isin(tail, indices)]
        for value in self.columns.values():
            value[holes] = value[tail]
        self.order[holes] = self.order[tail]
        self.size = new_size

    def __len__(self):
        # Return the number of pending or terminal regions covering the root domain.
        return self.size
