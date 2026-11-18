from math import factorial
import torch
from beartype import beartype
from .....settings import Settings
from .expression import ExpPolynomial
from .powers import multiply_linear, quadratic_coefficients, unit


@beartype
def exponential_envelopes(center: torch.Tensor, radius: torch.Tensor, settings: Settings) -> tuple[torch.Tensor, torch.Tensor]:
    # Construct lower and upper exponential envelopes on the supplied interval.
    results = []
    for nodes in (((-1., 2), (0., 2), (1., 2)), ((-1., 1), (0., 4), (1., 1))):
        matrix, values = [], []
        for point, multiplicity in nodes:
            for derivative in range(multiplicity):
                matrix.append([0. if power < derivative else factorial(power)/factorial(power-derivative)
                               *point**(power-derivative) for power in range(6)])
                values.append(radius**derivative*torch.exp(center+radius*point))
        coefficients = torch.linalg.solve(center.new_tensor(matrix), torch.stack(values, -1).unsqueeze(-1)).squeeze(-1)
        results.append(coefficients)
    guard = settings.fused_hermite_roundoff*torch.finfo(center.dtype).eps*torch.exp(center+radius)*(1+radius)**5
    results[0][..., 0] -= guard
    results[1][..., 0] += guard
    if not all(torch.isfinite(value).all() for value in results):
        raise FloatingPointError('Nonfinite Hermite exponential enclosure.')
    return tuple(results)


@beartype
def enclosure(expression: ExpPolynomial, center: torch.Tensor, transform: torch.Tensor,
              settings: Settings) -> tuple[torch.Tensor, torch.Tensor]:
    # Combine interpolation envelopes and remainder bounds over the supplied interval.
    dimension, degree = center.shape[-1], 6
    shape = next(iter(expression.terms.values())).constant.shape
    lower = unit(tuple(shape), center, dimension, degree)*0
    upper = lower.clone()
    center, transform = center[:, None], transform[:, None]
    tail = (1,)*dimension
    for key, polynomial in expression.terms.items():
        exponent = center.new_tensor(key)
        quadratic, linear = polynomial.quadratic, polynomial.linear
        constant = polynomial.constant+(linear*center).sum(-1)+torch.einsum('...i,...ij,...j->...', center, quadratic, center)
        slope = torch.einsum('...ji,...j->...i', transform, linear+torch.einsum('...ij,...j->...i', quadratic+quadratic.transpose(-1, -2), center))
        if not any(key):
            matrix = transform.transpose(-1, -2)@quadratic@transform
            value = quadratic_coefficients(constant, slope, matrix, degree)
            lower, upper = lower+value, upper+value
            continue
        if quadratic.any():
            raise ValueError('Quadratic exponential prefactors need a separate enclosure rule.')
        origin = (center*exponent).sum(-1).expand_as(constant)
        vector = torch.einsum('...ji,j->...i', transform, exponent).expand_as(slope)
        radius = vector.abs().sum(-1)
        lo, hi = exponential_envelopes(origin, radius, settings)
        power = unit(tuple(shape), center, dimension, degree)
        el, eu = power*0, power*0
        direction = vector/radius.clamp(min=settings.fused_active_radius)[..., None]
        for index in range(6):
            el = el+lo[..., index].reshape(*shape, *tail)*power
            eu = eu+hi[..., index].reshape(*shape, *tail)*power
            if index < 5:
                power = multiply_linear(power, torch.zeros_like(constant), direction)
        tiny = (radius < settings.fused_active_radius).reshape(*shape, *tail)
        one = unit(tuple(shape), center, dimension, degree)
        el = torch.where(tiny, one*torch.exp(origin-radius).reshape(*shape, *tail), el)
        eu = torch.where(tiny, one*torch.exp(origin+radius).reshape(*shape, *tail), eu)
        pl, pu = constant-slope.abs().sum(-1), constant+slope.abs().sum(-1)
        positive, negative = (pl >= 0).reshape(*shape, *tail), (pu <= 0).reshape(*shape, *tail)
        low = multiply_linear(torch.where(positive, el, eu), constant, slope)
        high = multiply_linear(torch.where(positive, eu, el), constant, slope)
        crossing = ~(positive | negative)
        low = torch.where(crossing, pl.reshape(*shape, *tail)*eu+multiply_linear(el, constant-pl, slope), low)
        high = torch.where(crossing, pl.reshape(*shape, *tail)*el+multiply_linear(eu, constant-pl, slope), high)
        lower, upper = lower+low, upper+high
    return lower, upper
