import operator
import torch
from ....abstraction.operators import Sum, ReLU, Scale
from ..registry import functions, methods


@functions.register(operator.add, torch.add)
@methods.register('add')
def addition(reader, node):
    # Translate addition into the shared sum operator.
    if node.kwargs:
        raise NotImplementedError('Addition keyword parameters require an explicit handler.')
    reader.emit(node, Sum(), node.args)


@functions.register(torch.relu)
@methods.register('relu')
def relu(reader, node):
    # Adapt a ReLU operation to the shared bound representation.
    reader.emit(node, ReLU(), node.args)


@methods.register('contiguous')
def contiguous(reader, node):
    # Preserve an FX contiguous call as an identity transformation in the abstract graph.
    reader.emit(node, Scale(1), (node.args[0],))
