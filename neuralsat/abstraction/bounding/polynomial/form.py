from beartype import beartype
from dataclasses import dataclass
import torch


@beartype
@dataclass
class Polynomial:
    # Store a batched quadratic form in normalized coordinates.
    linear: torch.Tensor
    bias: torch.Tensor
    matrix: torch.Tensor

    def affine(self, weight: torch.Tensor, offset: torch.Tensor) -> 'Polynomial':
        # Substitute an affine coordinate map into the quadratic form, including its constant shift.
        shifted = torch.einsum('bsij,bj->bsi', self.matrix, offset)
        bias = self.bias + (self.linear * offset[:, None]).sum(-1) + (shifted * offset[:, None]).sum(-1)
        linear = torch.einsum('bsi,bij->bsj', self.linear + 2 * shifted, weight)
        matrix = torch.einsum('bik,bsij,bjl->bskl', weight, self.matrix, weight)
        return Polynomial(linear, bias, matrix)

    def upper(self) -> torch.Tensor:
        # Bound a quadratic form over its normalized input box.
        diagonal = self.matrix.diagonal(dim1=-2, dim2=-1)
        off = self.matrix - torch.diag_embed(diagonal)
        return self.bias + self.linear.abs().sum(-1) + diagonal.clamp(min=0).sum(-1) + off.abs().sum((-1, -2))

    def prune(self, terms: int) -> 'Polynomial':
        # Discard excess polynomial cross terms and add their worst-case contribution to the bound.
        width = self.linear.shape[-1]
        indices = torch.triu_indices(width, width, 1, device=self.linear.device)
        values = self.matrix[..., indices[0], indices[1]] * 2
        count = min(terms, values.shape[-1])
        selected = values.abs().topk(count, dim=-1).indices
        retained = values.gather(-1, selected)
        loss = (values.abs().sum(-1) - retained.abs().sum(-1)).clamp(min=0)
        flat = torch.diag_embed(self.matrix.diagonal(dim1=-2, dim2=-1)).flatten(-2)
        positions = indices[0] * width + indices[1]
        positions = positions.expand_as(values).gather(-1, selected)
        flat = flat.scatter_add(-1, positions, retained / 2)
        reverse = (indices[1] * width + indices[0]).expand_as(values).gather(-1, selected)
        matrix = flat.scatter_add(-1, reverse, retained / 2).reshape_as(self.matrix)
        return Polynomial(self.linear, self.bias + loss, matrix)
