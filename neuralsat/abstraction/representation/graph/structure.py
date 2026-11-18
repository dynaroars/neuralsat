from beartype import beartype
from dataclasses import dataclass
from ...operators.base import Operator


@beartype
@dataclass(frozen=True)
class Node:
    # Associate an abstract operator with its output name and ordered input names.
    name: str
    operator: Operator
    parents: tuple[str, ...]


@beartype
@dataclass(frozen=True)
class Graph:
    # Store an ordered computation graph with validated input and node identities.
    inputs: tuple[str, ...]
    nodes: tuple[Node, ...]

    def ancestors(self, names):
        # Retain exactly the operators needed to compute the requested nodes and preserve their dependency order.
        required = set(names)
        for node in reversed(self.nodes):
            if node.name in required:
                required.update(node.parents)
        return Graph(self.inputs, tuple(node for node in self.nodes if node.name in required))

    def __post_init__(self) -> None:
        # Reject ambiguous names, missing parents, and invalid graph dependency order.
        known = set(self.inputs)
        if len(known) != len(self.inputs) or any(not name for name in self.inputs):
            raise ValueError('Graph inputs must have unique, nonempty names.')
        for node in self.nodes:
            if not node.name or node.name in known or not set(node.parents) <= known:
                raise ValueError('Nodes must have unique names and topologically ordered parents.')
            known.add(node.name)
