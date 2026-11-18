import torch
from ....abstraction.operators import from_module
from ..registry import nodes, functions, methods


@nodes.register('placeholder')
def placeholder(reader, node):
    # Bind an FX input name to its declared shape and graph input.
    reader.inputs[node.name] = tuple(next(reader.shapes))
    reader.names[node.name] = node.name


@nodes.register('call_module')
def module(reader, node):
    # Import an FX module call through the shared PyTorch operator registry.
    if node.kwargs or any(not isinstance(value, torch.fx.Node) for value in node.args):
        raise NotImplementedError('Module arguments must be graph tensors.')
    reader.emit(node, from_module(reader.module.get_submodule(node.target)), node.args)


@nodes.register('call_function')
def function(reader, node):
    # Dispatch an FX function call to its registered importer.
    functions.resolve(node.target)(reader, node)


@nodes.register('call_method')
def method(reader, node):
    # Dispatch an FX method call to its registered importer.
    methods.resolve(node.target)(reader, node)


@nodes.register('output')
def output(reader, node):
    # Bind the imported FX outputs to their emitted graph values.
    values = node.args[0]
    if isinstance(values, torch.fx.Node):
        values = (values,)
    reader.outputs = tuple(reader.names[value.name] for value in values)
