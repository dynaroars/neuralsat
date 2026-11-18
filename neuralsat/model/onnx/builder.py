from beartype import beartype
import torch
from ...abstraction.representation.graph.structure import Graph, Node
from ...abstraction.operators import Constant, Operator
from ...settings import Settings
from ..graph import LoadedModel, ModelGraph, Stage
from .tensors import Literal


@beartype
class Builder:
    # Construct concrete stages and abstract nodes while tracking available tensor names.
    def __init__(self, inputs: dict[str, tuple[int | str | None, ...]], settings: Settings):
        # Initialize imported graph inputs and the tables of available constants and node names.
        self.inputs, self.settings = inputs, settings
        self.nodes: list[Node] = []
        self.stages: list[Stage] = []
        self.constants: dict[str, torch.Tensor] = {}
        self.available = set(inputs)
        self.anchors = tuple(inputs)[:1]

    def fresh(self, prefix: str) -> str:
        # Allocate a graph name that cannot collide with existing values.
        index = len(self.nodes)
        while f'{prefix}_{index}' in self.available:
            index += 1
        return f'{prefix}_{index}'

    def constant(self, name: str, value: torch.Tensor) -> None:
        # Register a named constant for both concrete execution and abstract propagation.
        self.__names((name,))
        self.constants[name] = value.detach().clone()
        self.nodes.append(Node(name, Constant(value), self.anchors))
        self.stages.append(Stage((name,), (), Literal(value)))

    def emit(self, outputs: tuple[str, ...], parents: tuple[str, ...], module: torch.nn.Module,
             operators: tuple[Operator, ...]) -> None:
        # Bind concrete outputs and corresponding abstract nodes to the imported graph names.
        if len(outputs) != len(operators):
            raise ValueError('Every emitted tensor requires its own abstract operator.')
        missing = set(parents)-self.available
        if missing:
            raise ValueError(f'Handler references undefined parents: {sorted(missing)}.')
        self.__names(outputs)
        self.nodes.extend(Node(name, operator, parents) for name, operator in zip(outputs, operators, strict=True))
        self.stages.append(Stage(outputs, parents, module))

    def finish(self, outputs: tuple[str, ...]) -> LoadedModel:
        # Assemble the imported model and abstract graph after validating their declared outputs.
        if not outputs or not set(outputs) <= self.available:
            raise ValueError('Model outputs must name defined graph values.')
        required = set(outputs)
        for node in reversed(self.nodes):
            if node.name in required:
                required.update(node.parents)
        nodes = tuple(node for node in self.nodes if node.name in required)
        stages = tuple(stage for stage in self.stages if required.intersection(stage.outputs))
        graph = Graph(tuple(self.inputs), nodes)
        model = ModelGraph(tuple(self.inputs), outputs, stages)
        return LoadedModel(graph, model, self.inputs, outputs)

    def __names(self, names: tuple[str, ...]) -> None:
        # Validate names before introducing new values into the imported graph.
        if not names or any(not name for name in names) or len(set(names)) != len(names):
            raise ValueError('Emitted tensor names must be nonempty and unique.')
        if self.available.intersection(names):
            raise ValueError(f'Handler redefines existing values: {names}.')
        self.available.update(names)
