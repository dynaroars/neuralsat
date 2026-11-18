from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
import torch
from beartype import beartype


@beartype
@dataclass(frozen=True)
class Quantization:
    # Retain the scale, zero point, and axis describing a parameter's quantization.
    scheme: str
    dtype: torch.dtype
    scale: torch.Tensor
    zero_point: torch.Tensor
    axis: int | None


@beartype
@dataclass(frozen=True)
class StoredParameter:
    # Retain parameter storage words and their decoding metadata.
    storage: torch.Tensor
    quantization: Quantization | None


@beartype
@dataclass(frozen=True)
class Checkpoint:
    # Bind a loaded model definition to its stored parameter representations.
    path: Path
    model: torch.nn.Module
    parameters: Mapping[str, StoredParameter]
    aliases: Mapping[str, str]

    def __post_init__(self) -> None:
        # Freeze checkpoint metadata and validate its parameter bindings.
        object.__setattr__(self, 'parameters', MappingProxyType(dict(self.parameters)))
        object.__setattr__(self, 'aliases', MappingProxyType(dict(self.aliases)))
