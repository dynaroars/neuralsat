from time import monotonic
from beartype import beartype
import torch
from ...abstraction.bounding.intervals.propagation import propagate
from ...abstraction.bounding.intervals.bounds import Bounds
from ...abstraction.bounding.optimization.policy import scope
from .capability import supported
from .model import LeafModel
from .domains import encode
from .constraints import predicates, splits, strict_inputs
from .witness import validate


@beartype
def complete(problem, inputs, cache, settings, budget):
    # Resolve affine leaves with joint linear feasibility and validate every proposed concrete witness.
    names = (*problem.graph.inputs, *(node.name for node in problem.graph.nodes))
    cached = all(('lower', name) in cache.tensors and ('upper', name) in cache.tensors for name in names)
    values = ({name: Bounds(cache.tensors['lower', name], cache.tensors['upper', name]) for name in names}
              if cached else propagate(problem.graph, inputs, cache))
    eligible = supported(problem.graph, values)
    resolved = torch.zeros_like(eligible)
    for index in eligible.nonzero().flatten().tolist():
        if budget.expired:
            break
        selected = torch.tensor([index], device=eligible.device)
        local_values = {name: value.select(selected) for name, value in values.items()}
        local_cache = type(cache)({key: value.index_select(0, selected) for key, value in cache.tensors.items()})
        case = problem.cases[int(local_cache.tensors['case_id',][0])]
        try:
            with scope(settings):
                leaf = LeafModel(problem.graph, local_values, settings, budget)
        except TimeoutError:
            break
        if not encode(problem.domain, leaf.model, leaf.variables, local_values):
            leaf.model.freeProb()
            continue
        slack = leaf.model.addVar(lb=0)
        strict = predicates(problem, leaf, local_values, local_cache, slack)
        strict |= strict_inputs(case, leaf, slack)
        splits(problem.graph, leaf, local_cache)
        leaf.model.setObjective(slack*int(strict), 'maximize')
        if budget.expired:
            leaf.model.freeProb()
            break
        remaining = budget.deadline-monotonic()
        if remaining != float('inf'):
            leaf.model.setRealParam('limits/time', max(remaining, 0.))
        leaf.model.optimize()
        status = str(leaf.model.getStatus())
        if status == 'infeasible' or (status == 'optimal' and strict and leaf.model.getDualbound() <= 0):
            resolved[index] = True
        assignment = None
        if leaf.model.getNSols():
            point = {name: value.lower.new_tensor([leaf.model.getVal(variable) for variable in leaf.variables[name]])
                     .reshape_as(value.lower) for name, value in local_values.items() if name in inputs}
            assignment = validate(problem, case, point, local_values, local_cache)
        leaf.model.freeProb()
        if assignment is not None:
            resolved[index] = True
            return resolved, assignment
    return resolved, None
