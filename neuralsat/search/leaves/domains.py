from functools import singledispatch
from ...abstraction.constraints.domains.box import BoxDomain
from ...abstraction.constraints.domains.coupled import CoupledDomain


@singledispatch
def encode(domain, model, variables, values):
    # Reject domain relations without a registered linear encoding.
    return False


@encode.register(BoxDomain)
def __box(domain, model, variables, values):
    # Represent independent box domains through the existing variable bounds.
    return type(domain) is BoxDomain


@encode.register(CoupledDomain)
def __coupled(domain, model, variables, values):
    # Preserve each coupled coordinate's two linear distance inequalities.
    for pair in domain.couplings:
        shape = values[pair.left].lower.shape[1:]
        epsilon = pair.epsilon.broadcast_to(shape).flatten().tolist()
        for left, right, distance in zip(variables[pair.left], variables[pair.right], epsilon, strict=True):
            model.addCons(left-right <= distance)
            model.addCons(right-left <= distance)
    return True
