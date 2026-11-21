from beartype import beartype
import torch
from ....constraints.quadratic.graph import extract
from ...relational.blocks import role
from ...intervals.bounds import Bounds
from .forms import build
from ..halfspaces import Halfspaces
from ....representation.graph.structure import Graph
from ....representation.state.cache import BoundCache
from .....settings import Settings
from .....common.budget import Budget
from .dual import upper


@beartype
def tighten(graph: Graph, name: str, values: dict[str, Bounds], cache: BoundCache, positions: torch.Tensor,
            active: torch.Tensor, lower: torch.Tensor, upper_bound: torch.Tensor, settings: Settings,
            budget: Budget | None, planes: Halfspaces) -> None:
    # Intersect CaV endpoints with signed quadratic certificates on eligible affine/ReLU prefixes.
    if lower.dtype != torch.float64:
        return
    prefix = graph.ancestors((name,))
    try:
        relus = tuple(node for node in prefix.nodes if role(node.operator) == 'relu')
    except NotImplementedError:
        return
    names = (*prefix.inputs, *(node.name for node in relus))
    capacity = settings.clipping_quadratic_max_variables
    features = (*names, *(node.parents[0] for node in relus), name)
    if (not relus or sum(values[key].lower[0].numel() for key in names) > capacity
            or values[name].lower[0].numel() > capacity
            or any(values[key].lower.ndim < 2 for key in features)):
        return
    selected = active.any(1).nonzero().flatten()
    if not selected.numel():
        return
    inputs = {key: values[key].select(selected[:1]) for key in prefix.inputs}
    cut = extract(prefix, inputs, name, settings.intermediate_chunk_size)
    matrix = planes.matrix({key: values[key] for key in prefix.inputs})
    activations = tuple(cache.interval(node.name, values[node.name]) for node in relus)
    preactivation = tuple(cache.interval(node.parents[0], values[node.parents[0]]) for node in relus)
    batch_size = settings.clipping_quadratic_batch_size
    for rows in selected.split(batch_size):
        if budget is not None and budget.expired:
            break
        input_box = Bounds(*(torch.cat([getattr(values[key], side)[rows].flatten(1) for key in prefix.inputs], 1)
                             for side in ('lower', 'upper')))
        boxes = (input_box, *(box.select(rows) for box in activations))
        pre = tuple(box.select(rows) for box in preactivation)
        coordinates = positions[rows]
        forms = build(cut, boxes, pre, coordinates, (matrix[rows], planes.bias[rows]))
        hi, neg_lo = upper(forms, settings, budget).chunk(2, 1)
        __merge(lower, upper_bound, rows, coordinates, active[rows], -neg_lo, hi)


@beartype
def __merge(lower, upper, rows, coordinates, active, lo, hi):
    # Retain plain CaV bounds when the proposed intersection is nonfinite or crossed.
    row = rows[:, None]
    previous_lo, previous_hi = lower[row, coordinates], upper[row, coordinates]
    low = torch.maximum(previous_lo, lo)
    high = torch.minimum(previous_hi, hi)
    valid = active & torch.isfinite(lo) & torch.isfinite(hi) & (low <= high)
    lower[row, coordinates] = torch.where(valid, low, previous_lo)
    upper[row, coordinates] = torch.where(valid, high, previous_hi)
