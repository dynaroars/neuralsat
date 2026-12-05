from functools import singledispatch
from ...operators import Affine, Add, Sum, Scale, Constant, Linear, Conv2d, ConvTranspose2d, ElementwiseAffine, Flatten, Differences
from ...operators.arithmetic.difference import Difference
from ...operators.batch import BatchLift


@singledispatch
def is_affine(operator):
    # Lift unknown operators instead of assuming that their backward relaxation is an exact equality.
    return False


def __affine(operator):
    # Mark a registered exact affine operator for elimination from the lifted variable space.
    return True


for _type in (Affine, Add, Sum, Scale, Constant, Linear, Conv2d, ConvTranspose2d, ElementwiseAffine, Flatten, Difference, Differences):
    is_affine.register(_type)(__affine)


@is_affine.register(BatchLift)
def __batch(operator):
    # Resolve exactness through the model-batch wrapper without changing batch semantics.
    return is_affine(operator.operator)


@singledispatch
def contribute(operator, builder, node):
    # Reuse an unfamiliar operator's valid affine backward envelopes in the joint relaxation.
    from .envelopes import contribute as envelopes
    envelopes(operator, builder, node)
