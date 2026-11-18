from dataclasses import dataclass
from beartype import beartype
import onnx
import torch
from .builder import Builder


@beartype
@dataclass(frozen=True)
class Context:
    # Provide an ONNX handler with its node, attributes, version, and input accessors.
    builder: Builder
    node: onnx.NodeProto
    attributes: dict[str, object]
    version: int

    def input(self, index: int) -> str:
        # Resolve a required or optional ONNX input from the current graph context.
        if index >= len(self.node.input) or not self.node.input[index]:
            raise ValueError(f'{self.node.op_type} requires input {index}.')
        return self.node.input[index]

    def constant(self, index: int) -> torch.Tensor:
        # Resolve an input that must be a compile-time constant for the current handler.
        name = self.input(index)
        if name not in self.builder.constants:
            raise NotImplementedError(f'{self.node.op_type}: input {index} must be constant for this handler.')
        return self.builder.constants[name]

    def attributes_only(self, *names: str) -> None:
        # Reject ONNX attributes that the current handler does not support.
        unknown = set(self.attributes)-set(names)
        if unknown:
            raise NotImplementedError(f'{self.node.op_type}: unsupported attributes {sorted(unknown)}.')
