from beartype import beartype
from math import prod
import torch
from .coefficients import PatchWedge


@beartype
def coordinates(bounds, positions, settings=None):
    # Construct signed coordinate objectives as one-pixel channel patches for each selected position.
    features = tuple(bounds.lower.shape[1:])
    batch, count = bounds.lower.shape[0], positions.numel()
    height, width = features[-2:]
    channels = prod(features[:-2])
    from ....bounding.optimization.policy import current
    from ..identity import sparse_coordinates
    settings = current() if settings is None else settings
    if batch*2*count*channels*bounds.lower.element_size() > settings.patch_max_bytes:
        return sparse_coordinates(bounds, positions)
    locations = positions.repeat(2)
    coefficients = bounds.lower.new_zeros(batch, 2*count, channels)
    signs = torch.cat((bounds.lower.new_ones(count), -bounds.lower.new_ones(count)))
    indices = (locations//(height*width))[None, :, None].expand(batch, -1, -1)
    coefficients.scatter_(2, indices, signs[None, :, None].expand(batch, -1, -1))
    origins = torch.stack((locations//width % height, locations % width), -1)[None].expand(batch, -1, -1)
    return PatchWedge(coefficients.reshape(batch, 2*count, *features[:-2], 1, 1), origins, features)
