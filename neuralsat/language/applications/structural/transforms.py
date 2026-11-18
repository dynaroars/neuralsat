from beartype import beartype
from ...core.expression import Expression, constant
from ...nonlinear.functions import Cos, Sin
from ...tensor.operations import Stack, Where
from .affine import WarpAffine


@beartype
def Translate(image: object, dx: object, dy: object, *, interpolation: str = 'bilinear', padding: str = 'zeros') -> Expression:
    # Construct an inverse image-coordinate translation for symbolic warping.
    dx, dy = __scalar(dx), __scalar(dy)
    inverse = Stack(Stack(1, 0, -dx), Stack(0, 1, -dy))
    return WarpAffine(image, inverse, interpolation=interpolation, padding=padding)


@beartype
def Rotate(image: object, angle: object, *, center: tuple[object, object] | None = None,
           interpolation: str = 'bilinear', padding: str = 'zeros') -> Expression:
    # Construct the inverse coordinate transformation for a symbolic image rotation.
    image, angle = constant(image), __scalar(angle)
    if len(image.shape) != 4:
        raise ValueError('Rotate requires an NCHW image.')
    cx, cy = center if center is not None else ((image.shape[-1] - 1) / 2, (image.shape[-2] - 1) / 2)
    cx, cy = __scalar(cx), __scalar(cy)
    cosine, sine = Cos(angle), Sin(angle)
    inverse = Stack(Stack(cosine, -sine, cx - cosine * cx + sine * cy),
                    Stack(sine, cosine, cy - sine * cx - cosine * cy))
    return WarpAffine(image, inverse, interpolation=interpolation, padding=padding)


@beartype
def Brightness(image: object, offset: object) -> Expression:
    # Construct a symbolic additive brightness transformation.
    return constant(image) + offset


@beartype
def Contrast(image: object, factor: object, *, center: object = 0) -> Expression:
    # Construct a symbolic contrast transformation around its specified reference.
    return (constant(image) - center) * factor + center


@beartype
def Occlude(image: object, *, left: object, top: object, width: object, height: object, fill: object = 0) -> Expression:
    # Construct a symbolic rectangular occlusion with explicit extent and replacement value.
    image = constant(image)
    if len(image.shape) != 4:
        raise ValueError('Occlude requires an NCHW image.')
    left, top, width, height = (__scalar(value) for value in (left, top, width, height))
    x = constant(list(range(image.shape[-1])))
    y = constant(list(range(image.shape[-2]))).reshape(image.shape[-2], 1)
    inside = (x >= left) & (x < left + width) & (y >= top) & (y < top + height)
    return Where(inside, fill, image)


@beartype
def __scalar(value: object) -> Expression:
    # Require a scalar symbolic transformation parameter.
    expression = constant(value)
    if expression.shape or expression.sort != 'Real':
        raise TypeError('Transformation parameters must be numeric scalars.')
    return expression
