from pathlib import Path
from beartype import beartype
import onnx
from onnx import helper
from ...common.discovery import discover
from ...settings import DEFAULTS, Settings
from ..graph import LoadedModel
from .builder import Builder
from .context import Context
from .registry import resolve
from .tensors import shape, tensor
from .topology import ordered_nodes


@beartype
class Reader:
    # Import ONNX models while preserving graph dependencies and declared operator versions.
    def __init__(self, path: str | Path, settings: Settings = DEFAULTS):
        # Read the ONNX model and retain the requested import settings.
        self.model = onnx.load(path)
        self.settings = settings

    def read(self) -> LoadedModel:
        # Import ONNX nodes with versioned handlers and validate that every declared output is emitted.
        discover(__package__+'.handlers')
        graph = self.model.graph
        initializers = {value.name for value in graph.initializer}
        # Exclude initializer-backed ports from the symbolic model inputs.
        inputs = {value.name: shape(value) for value in graph.input if value.name not in initializers}
        builder = Builder(inputs, self.settings)
        versions = {value.domain: value.version for value in self.model.opset_import}
        for value in graph.initializer:
            builder.constant(value.name, tensor(value, self.settings))
        # Import nodes in dependency order using their declared operator versions.
        for node in ordered_nodes(graph):
            if node.domain not in versions:
                raise ValueError(f'Missing opset declaration for domain {node.domain!r}.')
            handler = resolve(node.domain, node.op_type, versions[node.domain])
            attributes = {value.name: helper.get_attribute_value(value) for value in node.attribute}
            outputs = set(filter(None, node.output))
            if outputs.intersection(builder.available):
                raise ValueError(f'{node.op_type} would redefine an existing value.')
            handler(Context(builder, node, attributes, versions[node.domain]))
            if not outputs <= builder.available:
                raise ValueError(f'{node.op_type} handler did not emit every declared output.')
        return builder.finish(tuple(value.name for value in graph.output))


@beartype
def load_onnx(path: str | Path, *, settings: Settings = DEFAULTS) -> LoadedModel:
    # Read an ONNX model through registered handlers for its declared opset versions.
    return Reader(path, settings).read()
