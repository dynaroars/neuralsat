from fractions import Fraction
from beartype import beartype
from ...abstraction.bounding.intervals.bounds import Bounds
from ...abstraction.bounding.intervals.propagation import propagate
from ...abstraction.bounding.problems.margin_witness import satisfies


@beartype
def validate(problem, case, point, region, cache):
    # Accept only points satisfying the exact specification, input region, domain, and split history.
    inputs = {name: Bounds(value, value) for name, value in point.items()}
    if any((value < region[name].lower).any() or (value > region[name].upper).any() for name, value in point.items()):
        return None
    if not bool(problem.domain.feasible(inputs).all()):
        return None
    assignment = {name: value[0] for name, value in point.items()}
    if not all(check.check(assignment) for check in case.checks):
        return None
    values = propagate(problem.graph, inputs)
    if not satisfies(case, problem.names, values, 0) or not __inside(problem.graph, values, cache):
        return None
    return {name: assignment[name].detach().clone() for name in case.inputs}


@beartype
def __inside(graph, values, cache):
    # Check split membership using exact comparisons against the computed point enclosures.
    if ('split', 'sign') not in cache.tensors:
        return True
    names = tuple(dict.fromkeys(name for node in graph.nodes for name in node.operator.branch_inputs(node.parents)))
    signs = cache.tensors['split', 'sign'][0]
    for slot in signs.nonzero().flatten().tolist():
        name = names[int(cache.tensors['split', 'node'][0, slot])]
        coordinate = int(cache.tensors['split', 'coordinate'][0, slot])
        sign = float(signs[slot])
        endpoint = values[name].upper if sign > 0 else values[name].lower
        point = Fraction(float(cache.tensors['split', 'point'][0, slot]))
        if Fraction(float(endpoint[0].flatten()[coordinate]))*Fraction(sign) > point*Fraction(sign):
            return False
    return True
