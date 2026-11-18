from itertools import product
import torch
from beartype import beartype
from ...bounding.problems.exponential.expression import ExpPolynomial


@beartype
def decoder_expressions(anchors: torch.Tensor, reference: torch.Tensor, threshold: torch.Tensor) -> ExpPolynomial:
    # Construct shared polynomial expressions for the decoded box geometry.
    anchors = anchors.reshape(-1, 4)
    basis = torch.eye(4, device=anchors.device, dtype=anchors.dtype)
    zero = anchors.new_zeros(len(anchors), 4)
    cx = ExpPolynomial.affine(anchors[:, 0], anchors[:, 2, None]*basis[0])
    cy = ExpPolynomial.affine(anchors[:, 1], anchors[:, 3, None]*basis[1])
    width = ExpPolynomial.exponential((0, 0, 1, 0), anchors[:, 2])
    height = ExpPolynomial.exponential((0, 0, 0, 1), anchors[:, 3])
    reference = reference.expand(len(anchors), 4)
    gw = ExpPolynomial.affine(reference[:, 2]-reference[:, 0], zero)
    gh = ExpPolynomial.affine(reference[:, 3]-reference[:, 1], zero)
    xs = (width, gw, cx+width.scale(anchors.new_tensor(.5))+ExpPolynomial.affine(-reference[:, 0], zero),
          cx.scale(anchors.new_tensor(-1))+width.scale(anchors.new_tensor(.5))+ExpPolynomial.affine(reference[:, 2], zero))
    ys = (height, gh, cy+height.scale(anchors.new_tensor(.5))+ExpPolynomial.affine(-reference[:, 1], zero),
          cy.scale(anchors.new_tensor(-1))+height.scale(anchors.new_tensor(.5))+ExpPolynomial.affine(reference[:, 3], zero))
    negative = (width*height+gw*gh).scale(-threshold)
    return ExpPolynomial.stack(tuple((x*y).scale(1+threshold)+negative for x, y in product(xs, ys))+(negative,))


@beartype
def size_basis(prototype: torch.Tensor) -> torch.Tensor:
    # Construct polynomial basis terms for decoded box dimensions.
    basis = torch.eye(4, dtype=prototype.dtype, device=prototype.device)
    scale = prototype.new_tensor(2).sqrt()
    basis[2:, 2:] = prototype.new_tensor([[1, 1], [1, -1]])/scale
    return basis


@beartype
class Coordinates(torch.nn.Module):
    # Select coordinate components used by geometric decoder expressions.
    def __init__(self, matrix: torch.Tensor):
        # Store the linear map used to extract geometric coordinates.
        super().__init__()
        self.register_buffer('matrix', matrix)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        # Apply the stored coordinate map to the concrete tensor.
        return value@self.matrix.T
