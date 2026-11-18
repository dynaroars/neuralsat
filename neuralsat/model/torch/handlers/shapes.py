import operator
from beartype import beartype
import torch
from ....abstraction.representation.graph.structure import Node
from ....abstraction.operators import Affine
from ....abstraction.operators.batch import Samplewise
from ..registry import functions, methods


@beartype
class TensorIndex(torch.nn.Module):
    # Apply static PyTorch indexing within one model execution, including its model batch axis.
    def __init__(self, indices):
        # Retain the immutable static index expression supplied by FX.
        super().__init__()
        self.indices = indices

    def forward(self, value):
        # Select model tensor values without touching the outer verification batch.
        return value[self.indices]


@beartype
class TensorReshape(torch.nn.Module):
    # Reshape one model execution independently of the verification batch.
    def __init__(self, shape):
        # Retain constant target dimensions, including PyTorch's inferred dimension marker.
        super().__init__()
        self.shape = tuple(shape)

    def forward(self, value):
        # Apply the declared model reshape to one verification sample.
        return value.reshape(self.shape)


@beartype
def emit(reader, node, module):
    # Register a whole-model affine transform while preserving the outer verification axis.
    operator = Affine(Samplewise(module))
    reader.nodes.append(Node(node.name, operator, (reader.names[node.args[0].name],)))
    reader.names[node.name] = node.name


@functions.register(operator.getitem)
@beartype
def indexing(reader, node):
    # Import static tensor indexing through a dedicated whole-model affine adapter.
    indices = node.args[1]
    entries = indices if isinstance(indices, tuple) else (indices,)
    if any(isinstance(value, torch.fx.Node) for value in entries):
        raise NotImplementedError('Symbolic FX tensor indices require an index relaxation.')
    emit(reader, node, TensorIndex(indices))


@functions.register(torch.reshape)
@methods.register('reshape', 'view')
@beartype
def reshape(reader, node):
    # Import constant-dimension reshaping without mixing verification samples.
    shape = node.args[1:]
    if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
        shape = shape[0]
    if any(type(value) is not int for value in shape):
        raise NotImplementedError('FX reshape dimensions must be static integers.')
    emit(reader, node, TensorReshape(shape))
