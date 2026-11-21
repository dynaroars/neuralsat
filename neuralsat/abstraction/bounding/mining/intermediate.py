from dataclasses import replace
from beartype import beartype
from ...constraints.hidden.region import RegionCuts
from ...representation.state.cache import BoundCache
from ..intervals.refinement import refine


@beartype
def tighten(context, cuts):
    # Refine shared intermediate bounds using only region-valid value facts from mined banks.
    valid = tuple(RegionCuts(cut.name, cut.names, cut.shapes, cut.data) for cut in cuts if cut.kind == 'value')
    if not valid or context.expired:
        return
    cache = BoundCache()
    cache.retain_intervals(context.bounds)
    settings = replace(context.settings, hidden_mining='disabled', mining_intermediate=False,
                       intermediate_iterations=context.settings.mining_keep_iterations)
    inputs = {name: context.bounds[name] for name in context.graph.inputs}
    values = refine(context.graph, inputs, settings, domain=context.domain, budget=context.budget,
                    constraints=valid, cache=cache)
    context.bounds.update(values)
