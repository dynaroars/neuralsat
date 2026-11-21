from math import prod
from beartype import beartype
import torch
from .segment import Segment
from .transfer import copy_host


@beartype
class Column:
    # Store pageable bounded segments with lazy padding for feature-schema growth.
    def __init__(self, features, dtype, fill, settings, size=0):
        # Represent historical missing rows without allocating feature tensors.
        self.features, self.dtype, self.fill, self.settings = tuple(features), dtype, fill, settings
        self.size = size
        self.segments = [Segment(0, size)] if size else []

    def row_limit(self, byte_limit=None):
        # Bound each allocation by rows and bytes except when one row alone exceeds the budget.
        limit = self.settings.domain_chunk_bytes if byte_limit is None else byte_limit
        row_bytes = max(1, prod(self.features))*torch.empty((), dtype=self.dtype).element_size()
        return max(1, min(self.settings.domain_chunk_rows, limit//row_bytes))

    def append(self, value, count):
        # Append new segments without moving existing rows or materializing absent fields.
        limit = min(self.row_limit(), self.row_limit(self.settings.domain_transfer_bytes))
        for offset in range(0, count, limit):
            length = min(limit, count-offset)
            tensor = None
            if value is not None:
                source = value[offset:offset+length]
                tensor = torch.empty(source.shape, dtype=self.dtype)
                copy_host(tensor, source, self.settings.domain_pin_memory)
            self.segments.append(Segment(self.size+offset, self.size+offset+length, tensor))
        self.size += count

    def materialize(self):
        # Copy contiguous segments directly without constructing full-frontier gather indices.
        output = torch.full((self.size, *self.features), self.fill, dtype=self.dtype)
        for segment in self.segments:
            if segment.value is not None:
                output[(slice(segment.start, segment.stop), *(slice(0, size) for size in segment.value.shape[1:]))] = segment.value
        return output

    def read(self, indices, output=None):
        # Gather selected rows while padding old narrow or absent segments to the current schema.
        indices = self.__indices(indices)
        if output is None:
            output = torch.empty((indices.numel(), *self.features), dtype=self.dtype)
        output.fill_(self.fill)
        for segment, positions, local in self.__groups(indices):
            if segment.value is not None:
                target = output[(slice(None), *(slice(0, size) for size in segment.value.shape[1:]))]
                target[positions] = segment.value.index_select(0, local)
        return output

    def write(self, indices, value):
        # Update selected rows while widening only bounded segments touched by the assignment.
        indices = self.__indices(indices)
        if not indices.numel():
            return
        value = torch.as_tensor(value, dtype=self.dtype, device='cpu')
        value = torch.broadcast_to(value, (indices.numel(), *self.features))
        selected = set(torch.searchsorted(self.__ends(), indices, right=True).tolist())
        limit = self.row_limit()
        self.segments = [piece for index, segment in enumerate(self.segments)
                         for piece in (segment.split(limit) if index in selected and segment.stop-segment.start > limit else [segment])]
        for segment, positions, local in self.__groups(indices):
            segment.widen(self.features, self.dtype, self.fill)
            segment.value[local] = value[positions]

    def truncate(self, size):
        # Release wholly removed tail segments and retain a view of a partial final segment.
        self.segments = [segment for segment in self.segments if segment.start < size]
        if self.segments and self.segments[-1].stop > size:
            segment = self.segments[-1]
            segment.value = None if segment.value is None else segment.value[:size-segment.start]
            segment.stop = size
        self.size = size

    def __indices(self, indices):
        # Normalize host row indices and reject out-of-range accesses before any mutation.
        if isinstance(indices, slice):
            indices = torch.arange(*indices.indices(self.size))
        indices = torch.as_tensor(indices, device='cpu')
        if indices.dtype == torch.bool:
            if indices.ndim != 1 or indices.numel() != self.size:
                raise IndexError('A Boolean domain mask must match the stored row count.')
            indices = indices.nonzero().flatten()
        indices = indices.to(torch.long).reshape(-1)
        indices = torch.where(indices < 0, indices+self.size, indices)
        if indices.numel() and bool(((indices < 0) | (indices >= self.size)).any()):
            raise IndexError('Domain row index is outside the stored cover.')
        return indices

    def __ends(self):
        # Construct the small row-boundary index for the current segment layout.
        return torch.tensor([segment.stop for segment in self.segments], dtype=torch.long)

    def __groups(self, indices):
        # Group gather positions by segment while preserving the caller's row order.
        groups = torch.searchsorted(self.__ends(), indices, right=True)
        order = groups.argsort(stable=True)
        identifiers, counts = groups[order].unique_consecutive(return_counts=True)
        offset = 0
        for identifier, count in zip(identifiers.tolist(), counts.tolist(), strict=True):
            positions = order[offset:offset+count]
            segment = self.segments[identifier]
            yield segment, positions, indices[positions]-segment.start
            offset += count

    def __getitem__(self, indices):
        # Preserve row-indexing access for scheduling metadata and direct column readers.
        scalar = not isinstance(indices, slice) and torch.as_tensor(indices).ndim == 0
        result = self.read(indices)
        return result[0] if scalar else result

    def __setitem__(self, indices, value):
        # Preserve terminal-mask and scheduling metadata assignment through the column facade.
        self.write(indices, value)
