from beartype import beartype
from .forms import linear
from .mapping import backward, identity


@beartype
def contribute(operator, builder, node):
    # Add lower and upper coordinate envelopes supplied by the existing abstract operator.
    wedge = identity(builder.values[node.name])
    inputs = tuple(builder.values[name] for name in node.parents)
    slope = operator.initialize_slope(inputs, wedge.shape[1])
    value = builder.forms[node.name]
    lower = backward(operator, builder, node, wedge, slope)
    negative_upper = backward(operator, builder, node, -wedge, slope)
    builder.bank.add('affine', linear(value-lower))
    builder.bank.add('affine', linear(value.scale(-1)-negative_upper))
