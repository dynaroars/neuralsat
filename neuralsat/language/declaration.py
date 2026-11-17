from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class TensorDeclaration:
    name: str
    dtype: str
    shape: tuple[int, ...]
    kind: str
    network: str
    onnx_name: str | None = None


@dataclass(frozen=True, slots=True)
class NetworkDeclaration:
    name: str
    inputs: tuple[TensorDeclaration, ...]
    outputs: tuple[TensorDeclaration, ...]
