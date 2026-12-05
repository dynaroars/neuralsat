from beartype import beartype
import torch
from ...operators import Minimum
from .registry import contribute
from .forms import linear


@contribute.register(Minimum)
@beartype
def minimum(operator, builder, node):
    # Relax each minimum by all of its own component upper inequalities without mixing objective groups.
    source, result = builder.forms[node.parents[0]], builder.forms[node.name]
    width = builder.values[node.parents[0]].lower.shape[-1]
    indices = torch.arange(result.bias.shape[1], device=result.bias.device).repeat_interleave(width)
    builder.bank.add('affine', linear(source-result.select(indices)))
