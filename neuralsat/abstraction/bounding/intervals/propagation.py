from beartype import beartype
from .bounds import Bounds
from ...representation.graph.structure import Graph


@beartype
def propagate(graph: Graph, inputs: dict[str, Bounds], cache=None) -> dict[str, Bounds]:
    # Propagate all input intervals through the graph in dependency order.
    if set(inputs) != set(graph.inputs):
        raise ValueError('Provide exactly the declared graph inputs.')
    # Propagate all subproblem intervals through the graph in dependency order.
    values = dict(inputs) if cache is None else {name: cache.interval(name, value) for name, value in inputs.items()}
    for node in graph.nodes:
        value = node.operator.interval(*(values[name] for name in node.parents))
        values[node.name] = value if cache is None else cache.interval(node.name, value)
    return values
