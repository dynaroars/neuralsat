import copy
from beartype import beartype
from ...abstraction.operators import Operator
import torch
from ...abstraction.representation.graph.structure import Graph, Node
from ...abstraction.operators.batch import BatchLift
from ...common.discovery import discover
from ..graph import LoadedModel
from .registry import nodes


@beartype
class Reader:
    # Import a traced PyTorch model through registered FX node handlers.
    def __init__(self, module: torch.nn.Module, shapes: tuple[tuple[int, ...], ...]):
        # Trace a frozen copy while preserving the caller's model and graph branches.
        self.module = torch.fx.symbolic_trace(copy.deepcopy(module).eval().requires_grad_(False))
        self.shapes = iter(shapes)
        self.inputs, self.outputs, self.nodes, self.names = {}, (), [], {}

    def emit(self, node: torch.fx.Node, operator: Operator, parents: tuple[torch.fx.Node, ...]) -> None:
        # Lift an imported operator and bind its FX output to the corresponding graph node.
        self.nodes.append(Node(node.name, BatchLift(operator), tuple(self.names[value.name] for value in parents)))
        self.names[node.name] = node.name

    def read(self) -> LoadedModel:
        # Dispatch FX nodes in dependency order and assemble the imported model graph.
        discover(__package__+'.handlers')
        # Dispatch each graph node to its registered importer.
        for node in self.module.graph.nodes:
            nodes.resolve(node.op)(self, node)
        graph = Graph(tuple(self.inputs), tuple(self.nodes))
        return LoadedModel(graph, self.module, self.inputs, self.outputs)


@beartype
def load_module(module: torch.nn.Module, shapes: tuple[tuple[int, ...], ...]) -> LoadedModel:
    # Trace a copied PyTorch module and import its graph through registered FX handlers.
    return Reader(module, shapes).read()
