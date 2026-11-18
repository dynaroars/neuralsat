from beartype import beartype
import torch
from .sparse import SparseWedge
from ....common.registry import Registry


coordinate_factories = Registry('coordinate objective representation')


@beartype
def sparse_identity(bounds, start: int, count: int):
    # Construct sparse positive and negative identity rows for a selected feature chunk.
    return sparse_coordinates(bounds, torch.arange(start, start+count, device=bounds.lower.device))


@beartype
def sparse_coordinates(bounds, positions: torch.Tensor):
    # Construct sparse positive and negative identity rows for explicitly selected feature coordinates.
    lower = bounds.lower
    count = positions.numel()
    batch, width = lower.shape[0], lower[0].numel()
    rows = torch.arange(2*count, device=lower.device)
    features = positions.repeat(2)
    batches = torch.arange(batch, device=lower.device).repeat_interleave(2*count)
    indices = torch.stack((batches, rows.repeat(batch), features.repeat(batch)))
    values = torch.cat((lower.new_ones(count), -lower.new_ones(count))).repeat(batch)
    tensor = torch.sparse_coo_tensor(indices, values, (batch, 2*count, width))
    return SparseWedge(tensor, tuple(lower.shape[1:]))


@beartype
def dense_identity(bounds, start: int, count: int):
    # Construct dense positive and negative identity rows for a selected feature chunk.
    return sparse_identity(bounds, start, count).dense()


@beartype
def dense_coordinates(bounds, positions: torch.Tensor):
    # Materialize selected positive and negative coordinate rows through the shared sparse constructor.
    return sparse_coordinates(bounds, positions).dense()


@beartype
def coordinate_objective(bounds, positions: torch.Tensor, settings):
    # Resolve the configured coordinate representation through its registered factory.
    name = {True: settings.spatial_intermediate_representation, False: 'dense'}[settings.sparse_intermediate_wedges]
    return coordinate_factories.resolve(name)(bounds, positions, settings)


@coordinate_factories.register('dense')
@beartype
def __dense(bounds, positions, settings):
    # Construct dense coordinates through the established identity implementation.
    return dense_coordinates(bounds, positions)


@coordinate_factories.register('sparse')
@beartype
def __sparse(bounds, positions, settings):
    # Construct sparse coordinates independently of the represented feature rank.
    return sparse_coordinates(bounds, positions)


@coordinate_factories.register('patch')
@beartype
def __patch(bounds, positions, settings):
    # Use local patches for spatial feature layouts and sparse coordinates for lower-rank features.
    if bounds.lower.ndim < 4:
        return sparse_coordinates(bounds, positions)
    from .patch import coordinates
    return coordinates(bounds, positions, settings)
