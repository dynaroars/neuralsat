from beartype import beartype
import torch
from .forms import AffineForm
from ...representation.wedges.state import dense


@beartype
def combine(terms, bias, forms) -> AffineForm:
    # Compose node-affine coefficients with their exact lifted-variable coordinate maps.
    prototype = next(iter(forms.values())).weight
    bias = bias.to(prototype)
    weight = prototype.new_zeros(*bias.shape, prototype.shape[-1])
    for name, coefficient in terms.items():
        coefficient = dense(coefficient).unsqueeze(-1).flatten(2).to(prototype)
        weight = weight+coefficient @ forms[name].weight
        bias = bias+(coefficient*forms[name].bias[:, None]).sum(-1)
    return AffineForm(weight, bias)


@beartype
def identity(value):
    # Allocate coordinate objective rows with the verification batch kept separate from feature axes.
    batch, width = value.lower.shape[0], value.lower[0].numel()
    return torch.eye(width, device=value.lower.device, dtype=value.lower.dtype).reshape(1, width, *value.lower.shape[1:]).expand(batch, -1, *value.lower.shape[1:])


@beartype
def backward(operator, builder, node, wedge, slope=None):
    # Convert a valid operator backward bound into an affine expression of the lifted variables.
    parents, bias = operator.backward(wedge, tuple(builder.values[name] for name in node.parents), slope)
    terms = {}
    for name, value in zip(node.parents, parents, strict=True):
        if value is not None:
            terms[name] = terms.get(name, 0)+dense(value)
    return combine(terms, bias, builder.forms)
