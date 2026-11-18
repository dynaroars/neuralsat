from beartype import beartype
from functools import singledispatch
from .sparse import SparseWedge
from ..slopes.view import materialize


@beartype
@singledispatch
def propagate(wedge, operator, inputs, slope):
    # Dispatch backward coefficient propagation by the wedge representation.
    return operator.backward(wedge, inputs, materialize(slope))


@beartype
@propagate.register(SparseWedge)
def sparse(wedge, operator, inputs, slope):
    # Invoke the operator's sparse coefficient-propagation rule.
    return operator.sparse_backward(wedge, inputs, materialize(slope))


@beartype
@singledispatch
def concretize(wedge, bounds):
    # Dispatch affine minimization to the wedge representation's domain rule.
    return bounds.minimum(wedge)


@beartype
@concretize.register(SparseWedge)
def sparse_minimum(wedge, bounds):
    # Minimize sparse affine coefficients over their input intervals.
    return wedge.minimum(bounds)
