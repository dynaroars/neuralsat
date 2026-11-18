from beartype import beartype
import torch
from ...common.registry import Registry


encoders = Registry('domain column encoding')


@beartype
def identity(value, settings):
    # Preserve a column's values and dtype during transfer into queue storage.
    return value


@beartype
def slope(value, settings):
    # Round cached slopes to the configured precision without changing optimizer parameter dtype.
    dtype = getattr(torch, settings.slope_cache_dtype, value.dtype)
    return value.to(dtype=dtype)


@beartype
def encode(key, value, settings):
    # Apply the registered column encoding while preserving all other domain state exactly.
    return encoders.entries.get(key[:2], identity)(value, settings)


encoders.register(('cache', 'slope'))(slope)
