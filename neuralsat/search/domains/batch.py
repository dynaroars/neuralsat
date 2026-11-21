from dataclasses import dataclass
from beartype import beartype
import torch
from ...abstraction.bounding.intervals.bounds import Bounds
from ...abstraction.representation.state.cache import BoundCache
from .columns import layout, extend, history_capacity


@beartype
@dataclass
class DomainBatch:
    # Keep aligned domain bounds, relaxation caches, identities, depths, and branch histories.
    tensors: dict

    @classmethod
    def root(cls, inputs, bound, cache, settings):
        # Construct the initial tensor batch with space for each permitted split decision.
        batch = next(iter(inputs.values())).lower.shape[0]
        device = bound.device
        tensors = {('bound',): bound.detach(), ('depth',): torch.zeros(batch, device=device, dtype=torch.long),
                   ('terminal',): torch.zeros(batch, device=device, dtype=torch.bool),
                   ('objective',): torch.arange(batch, device=device),
                   ('history_coordinate',): torch.full((batch, history_capacity(settings)), -1, device=device, dtype=torch.long),
                   ('history_value',): bound.new_zeros((batch, history_capacity(settings))),
                   ('history_side',): torch.zeros((batch, history_capacity(settings)), device=device, dtype=torch.bool)}
        for name, value in inputs.items():
            tensors['input_lower', name], tensors['input_upper', name] = value.lower, value.upper
        tensors.update({('cache', *key): value for key, value in cache.tensors.items()})
        result = cls(tensors)
        result.retain(cache, update_inputs=settings.clipping != 'disabled')
        return result

    @property
    def inputs(self):
        # Reconstruct named input enclosures without copying their tensor data.
        return {key[1]: Bounds(value, self.tensors['input_upper', key[1]])
                for key, value in self.tensors.items() if key[0] == 'input_lower'}

    @property
    def cache(self):
        # Expose cached abstraction data using the same verification-batch ordering.
        return BoundCache({key[1:]: value for key, value in self.tensors.items() if key[0] == 'cache'})

    def retain(self, cache, update_inputs=False):
        # Retain abstraction state and tightened input boxes with identical batch ordering.
        if update_inputs:
            for name, value in self.inputs.items():
                self.tensors['input_lower', name] = cache.tensors.get(('lower', name), value.lower).detach()
                self.tensors['input_upper', name] = cache.tensors.get(('upper', name), value.upper).detach()
        self.tensors.update({('cache', *key): value.detach() for key, value in cache.tensors.items()})

    def select(self, indices):
        # Gather or duplicate every domain field with a single shared parent-index mapping.
        return DomainBatch({key: value.index_select(0, indices).detach() for key, value in self.tensors.items()})

    def extend_history(self, needed):
        # Grow selected history columns together before adding a new split decision.
        for key, value in tuple(self.tensors.items()):
            axis, fill = layout(key)
            if axis == 1 and value.shape[1] < needed:
                self.tensors[key] = extend(value, (value.shape[0], needed), fill)

    @classmethod
    def concatenate(cls, batches):
        # Combine identically shaped child batches without changing any field ordering.
        columns = {}
        if any(set(batch.tensors) != set(batches[0].tensors) for batch in batches):
            raise ValueError('Concatenated domain batches must have identical state fields.')
        for key in batches[0].tensors:
            values = [batch.tensors[key] for batch in batches]
            axis, fill = layout(key)
            if axis is not None:
                width = max(value.shape[axis] for value in values)
                shapes = [list(value.shape) for value in values]
                for shape in shapes:
                    shape[axis] = width
                values = [extend(value, tuple(shape), fill) for value, shape in zip(values, shapes, strict=True)]
            columns[key] = torch.cat(values)
        return cls(columns)


    def __len__(self):
        # Return the number of aligned subproblems in this batch.
        return self.tensors['depth',].shape[0]
