from functools import singledispatch
from .forms import linear
from ...constraints.domains.box import BoxDomain
from ...constraints.domains.coupled import CoupledDomain
from ..clipping.domain import ClippedDomain


@singledispatch
def contribute(domain, builder):
    # Require an explicit adapter before claiming a joint representation of a constrained input domain.
    raise NotImplementedError(f'No joint domain definition for {type(domain).__name__}.')


@contribute.register(BoxDomain)
def __box(domain, builder):
    # Input boxes are already represented by the normalized lifted-variable domain.
    return None


@contribute.register(CoupledDomain)
def __coupled(domain, builder):
    # Keep every coordinate distance strip in the same Lagrangian as the activation constraints.
    for pair in domain.couplings:
        delta = builder.forms[pair.left]-builder.forms[pair.right]
        epsilon = pair.epsilon.expand(builder.values[pair.left].lower.shape[1:]).flatten()
        builder.bank.add('affine', linear(delta.shift(epsilon)))
        builder.bank.add('affine', linear(delta.scale(-1).shift(epsilon)))


@contribute.register(ClippedDomain)
def __clipped(domain, builder):
    # Preserve base-domain couplings while the original split and output guards retain clipping restrictions.
    contribute(domain.base, builder)
