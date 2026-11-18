from functools import singledispatch
from beartype import beartype
import torch
from ...operators.activation.relu import ReLU
from ...operators.activation.prelu import PReLU
from ...operators.batch import BatchLift
from ...constraints.domains.box import BoxDomain
from ...constraints.domains.coupled import CoupledDomain


@singledispatch
def coordinates(operator, value):
    # Refine all coordinates when the operator supplies no more selective requirement.
    return torch.ones_like(value.lower, dtype=torch.bool)


@coordinates.register(ReLU)
@coordinates.register(PReLU)
def __rectifier(operator, value):
    # Allocate intermediate objectives only for coordinates whose activation phase can change.
    return (value.lower < 0) & (value.upper > 0)


@coordinates.register(BatchLift)
def __lifted(operator, value):
    # Preserve verification and model axes while requesting the wrapped operator's coordinates.
    return coordinates(operator.operator, value)


@singledispatch
def shareable(domain):
    # Keep separate intermediate states for domain implementations without batch-invariance guarantees.
    return False


@shareable.register(BoxDomain)
def __box(domain):
    # Share identical boxes only for the exact independent-box implementation.
    return type(domain) is BoxDomain


@shareable.register(CoupledDomain)
def __coupled(domain):
    # Share identical boxes for coordinate couplings whose parameters have no verification-batch axis.
    return type(domain) is CoupledDomain


@beartype
def requests(graph, bounds):
    # Combine all consumers' coordinate requirements for each requested preactivation.
    selected = {}
    for node in graph.nodes:
        for name in node.operator.refinement_inputs(node.parents):
            if name in graph.inputs:
                continue
            mask = coordinates(node.operator, bounds[name])
            selected[name] = selected.get(name, torch.zeros_like(mask)) | mask
    return {name: mask.unsqueeze(-1).flatten(1).any(0).nonzero().flatten() for name, mask in selected.items()}
