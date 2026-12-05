from dataclasses import dataclass
from beartype import beartype
import torch


@beartype
@dataclass(frozen=True)
class AffineForm:
    # Express flattened graph coordinates as an affine map of normalized lifted variables.
    weight: torch.Tensor
    bias: torch.Tensor

    def __add__(self, other):
        # Add affine maps with matching or broadcastable coordinate axes.
        return AffineForm(self.weight+other.weight, self.bias+other.bias)

    def __sub__(self, other):
        # Subtract two affine coordinate maps.
        return self+other.scale(-1)

    def scale(self, factor):
        # Scale each affine row by its scalar or broadcast tensor factor.
        factor = torch.as_tensor(factor, device=self.bias.device, dtype=self.bias.dtype)
        return AffineForm(self.weight*factor.unsqueeze(-1), self.bias*factor)

    def shift(self, offset):
        # Add a constant to each affine row.
        return AffineForm(self.weight, self.bias+offset)

    def select(self, indices):
        # Select flattened output coordinates without changing lifted variable identities.
        return AffineForm(self.weight[:, indices], self.bias[:, indices])



@beartype
@dataclass(frozen=True)
class QuadraticForm:
    # Store each quadratic constraint as one outer-product factor and an affine residual.
    left: torch.Tensor
    right: torch.Tensor
    affine: AffineForm

    def scale(self, factor):
        # Scale the polynomial without allocating its Hessian.
        factor = torch.as_tensor(factor, device=self.affine.bias.device, dtype=self.affine.bias.dtype)
        return QuadraticForm(self.left*factor.unsqueeze(-1), self.right, self.affine.scale(factor))

    def add(self, affine: AffineForm):
        # Add an affine residual to the stored factored quadratic.
        return QuadraticForm(self.left, self.right, self.affine+affine)



@beartype
def product(left: AffineForm, right: AffineForm) -> QuadraticForm:
    # Expand a product of affine expressions while keeping its quadratic matrix factored.
    affine = AffineForm(left.weight*right.bias[..., None]+right.weight*left.bias[..., None], left.bias*right.bias)
    return QuadraticForm(left.weight, right.weight, affine)


@beartype
def linear(form: AffineForm) -> QuadraticForm:
    # Embed an affine inequality in the shared quadratic constraint representation.
    zero = torch.zeros_like(form.weight)
    return QuadraticForm(zero, zero, form)


@beartype
def concatenate(forms: tuple[QuadraticForm, ...], prototype: AffineForm) -> QuadraticForm:
    # Pack constraint rows with a well-shaped empty form when no constraints were contributed.
    empty = linear(AffineForm(prototype.weight[:, :0], prototype.bias[:, :0]))
    values = (*forms, empty)
    return QuadraticForm(torch.cat([value.left for value in values], 1), torch.cat([value.right for value in values], 1),
                         AffineForm(torch.cat([value.affine.weight for value in values], 1),
                                    torch.cat([value.affine.bias for value in values], 1)))
