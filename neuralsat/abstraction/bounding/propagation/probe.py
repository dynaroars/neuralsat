from beartype import beartype
import torch
from ..optimization.parameters import initialize
from ...representation.state.relaxation import restore_parameters
from .crown import backward
from ..optimization.policy import scope


@beartype
def fixed(graph, values, objectives, cache, key, settings, domain):
    # Probe a partition using parent slope and no goal or split beta optimization.
    rows = next(iter(objectives.values())).shape[1]
    state = initialize(graph, values, rows, settings)
    warm = cache.state(key)
    if warm is not None:
        restore_parameters(state.slope, warm.slope, present=warm.slope_present)
    with scope(settings), torch.no_grad():
        return backward(graph, values, objectives, state, domain=domain)
