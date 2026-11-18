import torch
from beartype import beartype


@beartype
def shift(polynomial: torch.Tensor, axis: int, dimension: int) -> torch.Tensor:
    # Transform polynomial coefficients to shifted normalized coordinates.
    position = polynomial.ndim-dimension+axis
    output = torch.zeros_like(polynomial)
    length = polynomial.shape[position]-1
    if polynomial.select(position, length).any():
        raise ValueError('Polynomial multiplication exceeds its allocated degree.')
    output.narrow(position, 1, length).copy_(polynomial.narrow(position, 0, length))
    return output


@beartype
def multiply_linear(polynomial: torch.Tensor, constant: torch.Tensor, linear: torch.Tensor) -> torch.Tensor:
    # Multiply polynomial coefficients by a linear factor.
    dimension = linear.shape[-1]
    tail = (1,)*dimension
    output = polynomial*constant.reshape(*constant.shape, *tail)
    for axis in range(dimension):
        coefficient = linear[..., axis].reshape(*linear.shape[:-1], *tail)
        output = output+shift(polynomial, axis, dimension)*coefficient
    return output


@beartype
def unit(shape: tuple[int, ...], prototype: torch.Tensor, dimension: int, degree: int) -> torch.Tensor:
    # Construct a unit monomial in the polynomial coefficient layout.
    polynomial = prototype.new_zeros(*shape, *((degree+1,)*dimension))
    polynomial[(..., *((0,)*dimension))] = 1
    return polynomial


@beartype
def quadratic_coefficients(constant: torch.Tensor, linear: torch.Tensor, quadratic: torch.Tensor,
                           degree: int) -> torch.Tensor:
    # Expand quadratic terms into the normalized polynomial coefficient layout.
    dimension = linear.shape[-1]
    output = unit(tuple(constant.shape), constant, dimension, degree)*constant.reshape(*constant.shape, *((1,)*dimension))
    for i in range(dimension):
        index = [0]*dimension
        index[i] += 1
        output[(..., *index)] += linear[..., i]
        for j in range(dimension):
            index[j] += 1
            output[(..., *index)] += quadratic[..., i, j]
            index[j] -= 1
    return output
