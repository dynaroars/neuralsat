from functools import singledispatch
from beartype import beartype
import torch
from .bounds import Bounds
from ..propagation.crown import backward
from ...operators.activation.relu import ReLU
from ...operators.activation.prelu import PReLU
from ...operators.batch import BatchLift
from ..optimization.policy import scope
from ...representation.state.relaxation import BoundState
from ...representation.wedges.batch import restore


@singledispatch
@beartype
def parameters(operator, inputs, rows, settings):
    # Preserve the configured initialization precision for operators without an equivalent implicit default.
    value = operator.initialize_slope(inputs, rows)
    return None if value is None else value.to(getattr(torch, settings.slope_dtype)).detach()


@parameters.register(ReLU)
@parameters.register(PReLU)
@parameters.register(BatchLift)
@beartype
def __registered(operator, inputs, rows, settings):
    # Use registered shortcuts only when initialization and backward methods retain their registered behavior.
    methods = tuple(getattr(getattr(operator, name), '__func__', None)
                    for name in ('initialize_slope', 'backward', 'sparse_backward'))
    return __defaults.get(methods, parameters.dispatch(object))(operator, inputs, rows, settings)


@beartype
def __implicit(operator, inputs, rows, settings):
    # Let backward propagation construct exact binary default slopes only where coefficients reach a rectifier.
    return None


@beartype
def __lifted(operator, inputs, rows, settings):
    # Preserve model-sample axes while delegating initialization to the wrapped operator's registered rule.
    batch, size = inputs[0].lower.shape[:2]
    merged = tuple(Bounds.from_validated(value.lower.flatten(0, 1), value.upper.flatten(0, 1)) for value in inputs)
    return restore(parameters(operator.operator, merged, rows, settings), batch, size)


@beartype
def evaluate(graph, bounds, objectives, settings, domain):
    # Evaluate initial CROWN bounds without optimizer snapshots when no relaxation state will be retained.
    graph = graph.ancestors(objectives)
    rows = next(iter(objectives.values())).shape[1]
    state = BoundState()
    with scope(settings), torch.no_grad():
        for node in graph.nodes:
            value = parameters(node.operator, tuple(bounds[name] for name in node.parents), rows, settings)
            if value is not None:
                if value.shape[:2] != (bounds[node.name].lower.shape[0], rows):
                    raise ValueError('Relaxation parameters must start with batch and objective axes.')
                state.slope[node.name] = value
        return backward(graph, bounds, objectives, state, domain=domain)


__defaults = {(operator.initialize_slope, operator.backward, operator.sparse_backward): __implicit
              for operator in (ReLU, PReLU)}
__defaults[BatchLift.initialize_slope, BatchLift.backward, BatchLift.sparse_backward] = __lifted
