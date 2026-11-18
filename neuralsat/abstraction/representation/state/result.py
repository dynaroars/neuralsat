from beartype import beartype
from ...bounding.propagation.crown import BoundResult
from ..wedges.state import detach, retain


@beartype
def detached(result: BoundResult) -> BoundResult:
    # Preserve a valid affine certificate without retaining its optimization graph.
    return BoundResult(result.lower.detach(), {name: detach(value) for name, value in result.input_wedges.items()},
                       {name: detach(value) for name, value in result.wedges.items()}, result.intercept.detach())


@beartype
def retained(current: BoundResult, best: BoundResult, mask) -> BoundResult:
    # Retain each improved bound together with its matching affine coefficients and intercept.
    return BoundResult(retain(current.lower, best.lower, mask),
                       {name: retain(value, best.input_wedges[name], mask) for name, value in current.input_wedges.items()},
                       {name: retain(value, best.wedges[name], mask) for name, value in current.wedges.items()},
                       retain(current.intercept, best.intercept, mask))
