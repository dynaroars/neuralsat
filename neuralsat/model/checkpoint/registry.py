from collections.abc import Mapping
from functools import singledispatch
import torch
from beartype import beartype

from ...common.registry import Registry
from .source import StoredParameter


quantization_schemes = Registry('checkpoint parameter encoding')


@singledispatch
@beartype
def parameter_tensors(module: torch.nn.Module) -> Mapping[str, torch.Tensor]:
    # Resolve the registered extractor for a module's stored parameters.
    return dict(module.named_parameters(recurse=False, remove_duplicate=False))


@beartype
def stored_parameter(value: torch.Tensor) -> StoredParameter:
    # Decode a parameter through its registered storage representation.
    key = (value.qscheme(), value.dtype) if value.is_quantized else None
    return quantization_schemes.resolve(key)(value)
