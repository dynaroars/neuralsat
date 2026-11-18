from dataclasses import dataclass
import torch
from beartype import beartype


@beartype
@dataclass(frozen=True)
class Quadratic:
    # Represent a quadratic expression through its constant, linear, and matrix coefficients.
    constant: torch.Tensor
    linear: torch.Tensor
    quadratic: torch.Tensor

    def __add__(self, other: 'Quadratic') -> 'Quadratic':
        # Add corresponding constant, linear, and quadratic coefficients.
        return Quadratic(self.constant+other.constant, self.linear+other.linear, self.quadratic+other.quadratic)

    def scale(self, factor: torch.Tensor) -> 'Quadratic':
        # Multiply expression coefficients by a fixed scaling value.
        return Quadratic(self.constant*factor, self.linear*factor[..., None], self.quadratic*factor[..., None, None])

    def __mul__(self, other: 'Quadratic') -> 'Quadratic':
        # Multiply affine prefactors and reject products that would exceed quadratic degree.
        if self.quadratic.any() or other.quadratic.any():
            raise ValueError('Exponential polynomial construction only multiplies affine prefactors.')
        return Quadratic(self.constant*other.constant,
                         self.constant[..., None]*other.linear+other.constant[..., None]*self.linear,
                         self.linear[..., :, None]*other.linear[..., None, :])


@beartype
@dataclass(frozen=True)
class ExpPolynomial:
    # Represent sums of polynomial terms multiplied by exponentials.
    terms: dict[tuple[int, ...], Quadratic]

    def evaluate(self, values: torch.Tensor) -> torch.Tensor:
        # Evaluate each polynomial prefactor times its exponential and sum the terms.
        variables = values.unsqueeze(-2)
        output = None
        for key, polynomial in self.terms.items():
            prefactor = (polynomial.constant+(polynomial.linear*variables).sum(-1)
                         +torch.einsum('...i,...ij,...j->...', variables, polynomial.quadratic, variables))
            term = prefactor*torch.exp((variables*variables.new_tensor(key)).sum(-1))
            output = term if output is None else output+term
        if output is None:
            raise ValueError('An exponential polynomial must have at least one term.')
        return output

    @classmethod
    def affine(cls, constant: torch.Tensor, linear: torch.Tensor) -> 'ExpPolynomial':
        # Represent an affine expression as a polynomial with zero exponential exponent.
        dimension = linear.shape[-1]
        return cls({(0,)*dimension: Quadratic(constant, linear, linear.new_zeros(*linear.shape, dimension))})

    @classmethod
    def exponential(cls, exponent: tuple[int, ...], coefficient: torch.Tensor) -> 'ExpPolynomial':
        # Construct an exponential-polynomial representation from the supplied coefficients.
        dimension = len(exponent)
        return cls({exponent: Quadratic(coefficient, coefficient.new_zeros(*coefficient.shape, dimension),
                                        coefficient.new_zeros(*coefficient.shape, dimension, dimension))})

    def __add__(self, other: 'ExpPolynomial') -> 'ExpPolynomial':
        # Combine terms sharing the same exponential factor.
        terms = dict(self.terms)
        for key, value in other.terms.items():
            terms[key] = terms[key]+value if key in terms else value
        return ExpPolynomial(terms)

    def scale(self, factor: torch.Tensor) -> 'ExpPolynomial':
        # Multiply expression coefficients by a fixed scaling value.
        return ExpPolynomial({key: value.scale(factor) for key, value in self.terms.items()})

    def __mul__(self, other: 'ExpPolynomial') -> 'ExpPolynomial':
        # Multiply prefactors and merge terms whose exponent vectors sum to the same value.
        terms = {}
        for left, a in self.terms.items():
            for right, b in other.terms.items():
                key, value = tuple(x+y for x, y in zip(left, right, strict=True)), a*b
                terms[key] = terms[key]+value if key in terms else value
        return ExpPolynomial(terms)

    @classmethod
    def stack(cls, expressions: tuple['ExpPolynomial', ...]) -> 'ExpPolynomial':
        # Stack expression coefficients while retaining their common algebraic representation.
        first = next(iter(expressions[0].terms.values()))
        zero = first.scale(torch.zeros_like(first.constant))
        keys = sorted(set().union(*(value.terms for value in expressions)))
        terms = {}
        for key in keys:
            values = tuple(expression.terms.get(key, zero) for expression in expressions)
            terms[key] = Quadratic(torch.stack([value.constant for value in values], -1),
                                   torch.stack([value.linear for value in values], -2),
                                   torch.stack([value.quadratic for value in values], -3))
        return cls(terms)

    def select(self, indices: torch.Tensor) -> 'ExpPolynomial':
        # Select the same batch entries from every polynomial coefficient tensor.
        return ExpPolynomial({key: Quadratic(value.constant[indices], value.linear[indices], value.quadratic[indices])
                              for key, value in self.terms.items()})
