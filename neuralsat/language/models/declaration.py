from beartype import beartype
from dataclasses import dataclass


@beartype
@dataclass(frozen=True, slots=True)
class TensorDeclaration:
    # Retain the declared tensor name, shape, and numeric type.
    name: str
    dtype: str
    shape: tuple[int, ...]
    kind: str
    network: str
    onnx_name: str | None = None


@beartype
@dataclass(frozen=True, slots=True)
class NetworkDeclaration:
    # Retain the declared network identity and its input and output metadata.
    name: str
    inputs: tuple[TensorDeclaration, ...]
    outputs: tuple[TensorDeclaration, ...]
