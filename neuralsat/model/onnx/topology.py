from collections import deque
from beartype import beartype
import onnx


@beartype
def ordered_nodes(graph: onnx.GraphProto) -> tuple[onnx.NodeProto, ...]:
    # Topologically order graph nodes and reject missing, conflicting, or cyclic dependencies.
    for values in (graph.input, graph.initializer):
        names = [value.name for value in values]
        if len(set(names)) != len(names) or any(not name for name in names):
            raise ValueError('ONNX input and initializer names must be nonempty and unique.')
    available = {value.name for value in graph.input} | {value.name for value in graph.initializer}
    producers, consumers, waiting = {}, {}, {}
    for index, node in enumerate(graph.node):
        for name in filter(None, node.output):
            if name in available or name in producers:
                raise ValueError(f'ONNX value {name!r} has multiple producers.')
            producers[name] = index
        waiting[index] = set(filter(None, node.input))-available
        for name in waiting[index]:
            consumers.setdefault(name, []).append(index)
    missing = set().union(*waiting.values())-producers.keys() if waiting else set()
    missing.update(value.name for value in graph.output if value.name not in available and value.name not in producers)
    if missing:
        raise ValueError(f'ONNX graph references undefined values: {sorted(missing)}.')
    ready = deque(index for index, dependencies in waiting.items() if not dependencies)
    result = []
    while ready:
        index = ready.popleft()
        node = graph.node[index]
        result.append(node)
        for name in node.output:
            for child in consumers.get(name, ()):
                waiting[child].remove(name)
                if not waiting[child]:
                    ready.append(child)
    if len(result) != len(graph.node):
        raise ValueError('ONNX graph contains a dependency cycle.')
    return tuple(result)
