from beartype import beartype
from ...language.numerics.precision import enclose


@beartype
def predicates(problem, leaf, values, cache, slack):
    # Encode all asserted output rows jointly with positive slack for strict predicates.
    offset = cache.tensors['row_bias',]+problem.correction(values, cache)
    active = cache.tensors['row_active',][0]
    strict = cache.tensors['row_strict',][0]
    for row in active.nonzero().flatten().tolist():
        terms = {name: cache.tensors['coefficient', name][0, row] for name in set(problem.names.values())}
        expression = leaf.expression(terms)+float(offset[0, row])
        leaf.model.addCons(expression+slack*int(strict[row]) <= 0)
    return bool((active & strict).any())


@beartype
def splits(graph, leaf, cache):
    # Retain every stored activation split as an explicit inequality in the affine region.
    if ('split', 'sign') not in cache.tensors:
        return
    names = tuple(dict.fromkeys(name for node in graph.nodes for name in node.operator.branch_inputs(node.parents)))
    signs = cache.tensors['split', 'sign'][0]
    for slot in signs.nonzero().flatten().tolist():
        name = names[int(cache.tensors['split', 'node'][0, slot])]
        coordinate = int(cache.tensors['split', 'coordinate'][0, slot])
        point = float(cache.tensors['split', 'point'][0, slot])
        sign = float(signs[slot])
        leaf.model.addCons(sign*leaf.variables[name][coordinate] <= sign*point)


@beartype
def strict_inputs(case, leaf, slack):
    # Encourage interior witnesses for strict input assertions without narrowing their closed relaxation.
    signs = {'<': 1, '>': -1}
    used = False
    for check in case.checks:
        if check.relation not in signs:
            continue
        sign = signs[check.relation]
        for coordinate, threshold in zip(check.indices.flatten().tolist(), check.values, strict=True):
            endpoint = enclose(sign*threshold, dtype='float64').upper
            leaf.model.addCons(sign*leaf.variables[check.name][coordinate]+slack <= endpoint)
        used = True
    return used
