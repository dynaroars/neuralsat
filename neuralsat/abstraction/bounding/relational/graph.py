from heapq import heappop, heappush
from ....settings import DEFAULTS, Settings
from beartype import beartype
from ...representation.graph.structure import Graph, Node
from ...operators import Affine
from ...operators.shape.indexing import Slice
from ...operators.arithmetic.difference import Difference
from .registry import paired


@beartype
def couple(graph: Graph, pairs: tuple[tuple[str, str], ...], settings: Settings = DEFAULTS) -> Graph:
    # Replace paired execution nodes with shared relational operators in dependency order.
    nodes = {node.name: node for node in graph.nodes}
    # Group paired operators while retaining unpaired nodes as independent groups.
    groups, owner = [], {}
    for left, right in pairs:
        operator = paired(nodes[left].operator, settings)
        if operator is None:
            continue
        if left in owner or right in owner:
            raise ValueError('A graph node can belong to only one paired relaxation.')
        owner[left] = owner[right] = len(groups)
        groups.append(((nodes[left], nodes[right]), operator))
    for node in graph.nodes:
        if node.name not in owner:
            owner[node.name] = len(groups)
            groups.append(((node,), None))
    parents = [{owner[name] for node in members for name in node.parents if name in owner}
               for members, _ in groups]
    users = {index: [] for index in range(len(groups))}
    for index, dependencies in enumerate(parents):
        for dependency in dependencies:
            users[dependency].append(index)
    # Rebuild dependency order after merging nodes from the two executions.
    ready = []
    for index, dependencies in enumerate(parents):
        if not dependencies:
            heappush(ready, index)
    output, names, visited = [], set(nodes).union(graph.inputs), 0
    while ready:
        index = heappop(ready)
        members, operator = groups[index]
        output.extend(__emit(members, operator, names))
        visited += 1
        for user in users[index]:
            parents[user].remove(index)
            if not parents[user]:
                heappush(ready, user)
    if visited != len(groups):
        raise ValueError('Pairing creates a cycle; executions must have compatible dependency order.')
    return Graph(graph.inputs, tuple(output))


def __emit(members, operator, names):
    # Emit a paired difference node and projections preserving the original output names.
    if operator is None:
        return members
    left, right = members
    if len(left.parents) != 1 or len(right.parents) != 1:
        raise ValueError('This paired operator requires one input per execution.')
    index = len(names)
    while f'paired_{index}' in names or f'difference_{index}' in names:
        index += 1
    difference, joint = f'difference_{index}', f'paired_{index}'
    names.update((difference, joint))
    parents = (left.parents[0], right.parents[0])
    # Expose the shared difference and project both outputs back to their original names.
    return (Node(difference, Difference(), parents), Node(joint, operator, (*parents, difference)),
            Node(left.name, Affine(Slice((0,))), (joint,)), Node(right.name, Affine(Slice((1,))), (joint,)))
