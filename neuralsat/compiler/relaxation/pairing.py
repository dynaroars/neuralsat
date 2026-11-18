from itertools import combinations
from ...abstraction.bounding.relational import couple


def relational_graph(builder, graph):
    # Match corresponding nodes across disjoint executions of each shared model.
    pairs, used = [], set()
    for key, calls in builder.executions.items():
        model = builder.models[key]
        for left, right in combinations(calls, 2):
            names = {mapping[node.name] for mapping in (left, right) for node in model.graph.nodes}
            # Keep execution pairs disjoint so each node belongs to at most one paired relaxation.
            if names.intersection(used):
                continue
            # Match corresponding nodes using their shared model identity rather than traversal position.
            pairs.extend((left[node.name], right[node.name]) for node in model.graph.nodes)
            used.update(names)
    return couple(graph, tuple(pairs), builder.settings)
