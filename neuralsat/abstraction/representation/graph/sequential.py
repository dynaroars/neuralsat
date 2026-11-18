from beartype import beartype
import torch
from .structure import Graph, Node
from ...operators.conversion import from_module


@beartype
def from_sequential(model: torch.nn.Sequential) -> Graph:
    # Convert sequential modules into graph nodes using registered operator adapters.
    nodes, parent = [], 'input'
    for name, module in model.named_children():
        nodes.append(Node(name, from_module(module), (parent,)))
        parent = name
    return Graph(('input',), tuple(nodes))
