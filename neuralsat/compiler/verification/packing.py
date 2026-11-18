from math import prod
from fractions import Fraction
from beartype import beartype
import torch
from ..lowering.engine import Lowerer
from ...language.specification import Specification
from ...language.numerics.precision import enclose
from ...abstraction.bounding.intervals.bounds import Bounds
from ...abstraction.representation.graph.structure import Graph
from ...abstraction.representation.state.cache import BoundCache
from ...abstraction.constraints.domains.box import BoxDomain
from ...abstraction.bounding.problems.margins import MarginProblem


@beartype
def pack(clauses, settings):
    # Build one numeric graph with independently indexed exact objective rows for compatible cases.
    inputs = {name: Bounds(torch.cat([case.inputs[name].lower for case in clauses]),
                           torch.cat([case.inputs[name].upper for case in clauses])) for name in clauses[0].inputs}
    if not inputs:
        zero = torch.zeros((len(clauses), 1), device=settings.device, dtype=getattr(torch, settings.dtype))
        inputs = {'__constant_anchor': Bounds(zero, zero)}
    builder = Lowerer(Specification(), inputs, {}, settings)
    atoms = clauses[0].atoms
    names = {identity: builder.numeric(atoms[identity]) for identity in sorted(atoms)}
    graph = Graph(tuple(inputs), tuple(builder.nodes))
    batch, rows = len(clauses), max(1, max(len(case.rows) for case in clauses))
    prototype = next(iter(inputs.values())).lower
    cache = BoundCache()
    cache.tensors['case_id',] = torch.arange(batch, device=prototype.device)
    cache.tensors['row_active',] = torch.zeros((batch, rows), device=prototype.device, dtype=torch.bool)
    cache.tensors['row_strict',] = torch.zeros((batch, rows), device=prototype.device, dtype=torch.bool)
    cache.tensors['row_bias',] = prototype.new_zeros(batch, rows)
    for identity, name in names.items():
        shape = (batch, rows, *atoms[identity].shape)
        cache.tensors['coefficient', name] = prototype.new_zeros(shape)
        cache.tensors['coefficient_error', name] = prototype.new_zeros(shape)
    for index, case in enumerate(clauses):
        for row, cell in enumerate(case.rows):
            cache.tensors['row_active',][index, row] = True
            cache.tensors['row_strict',][index, row] = case.strict[row]
            cache.tensors['row_bias',][index, row] = enclose(cell.offset, dtype=settings.dtype).lower
            merged = {}
            for (identity, coordinate), coefficient in cell.terms.items():
                key = (names[identity], coordinate)
                merged[key] = merged.get(key, Fraction(0))+coefficient
            for (name, coordinate), coefficient in merged.items():
                endpoint = enclose(coefficient, dtype=settings.dtype)
                cache.tensors['coefficient', name][index, row].reshape(-1)[coordinate] = endpoint.lower
                cache.tensors['coefficient_error', name][index, row].reshape(-1)[coordinate] = endpoint.upper-endpoint.lower
    return MarginProblem(graph, names, tuple(clauses), clauses[0].domain), inputs, cache
