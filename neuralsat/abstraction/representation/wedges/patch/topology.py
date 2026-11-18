from dataclasses import dataclass
from beartype import beartype
import torch
from ..geometry import current


@beartype
@dataclass(frozen=True)
class PatchGeometry:
    # Retain integer origins and their reusable spatial indices and padding mask.
    source: torch.Tensor
    indices: torch.Tensor
    valid: torch.Tensor

    @property
    def bytes(self):
        # Charge retained backing allocations conservatively against the shared topology budget.
        return sum(value.untyped_storage().nbytes() for value in (self.source, self.indices, self.valid))


@beartype
def positions(origins, patch_shape, feature_shape):
    # Reuse mutation-safe integer patch coordinates inside the bounded abstraction execution scope.
    cache = current()
    if cache is None or cache.limit <= 0:
        result = __build(origins, patch_shape, feature_shape)
        return result.indices, result.valid
    key = ('patch', id(origins), origins.data_ptr(), origins.untyped_storage().data_ptr(),
           origins.storage_offset(), origins._version, tuple(origins.shape), origins.stride(),
           origins.device, origins.dtype, tuple(patch_shape[-2:]), tuple(feature_shape[-2:]))
    result = cache.get(key)
    if result is None:
        result = __build(origins, patch_shape, feature_shape)
        cache.put(key, result)
    return result.indices, result.valid


@beartype
def __build(origins, patch_shape, feature_shape):
    # Map local patch coordinates to global spatial indices and identify image padding.
    height, width = feature_shape[-2:]
    y = origins[..., 0, None, None]+torch.arange(patch_shape[-2], device=origins.device)[None, None, :, None]
    x = origins[..., 1, None, None]+torch.arange(patch_shape[-1], device=origins.device)[None, None, None, :]
    valid = (y >= 0) & (y < height) & (x >= 0) & (x < width)
    return PatchGeometry(origins, (y*width+x).clamp(0, height*width-1), valid)
