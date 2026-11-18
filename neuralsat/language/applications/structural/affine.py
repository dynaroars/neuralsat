from beartype import beartype
from ...core.expression import Expression, constant
from ...tensor.node import node


@beartype
def WarpAffine(image: object, inverse: object, *, output_size: tuple[int, int] | None = None,
               interpolation: str = 'bilinear', padding: str = 'zeros') -> Expression:
    # Construct a symbolic image warp with explicit interpolation and padding semantics.
    image, inverse = constant(image), constant(inverse)
    if image.sort != 'Real' or len(image.shape) != 4 or min(image.shape[-2:]) == 0:
        raise ValueError('WarpAffine requires an NCHW image with nonempty spatial dimensions.')
    if inverse.sort != 'Real' or inverse.shape not in ((2, 3), (image.shape[0], 2, 3)):
        raise ValueError('The inverse pixel-coordinate transform must have shape (2, 3) or (N, 2, 3).')
    size = image.shape[-2:] if output_size is None else output_size
    if not isinstance(size, tuple) or len(size) != 2 or any(type(item) is not int or item <= 0 for item in size):
        raise ValueError('Output size must be a pair of positive integers.')
    if interpolation not in ('nearest', 'bilinear') or padding not in ('zeros', 'border'):
        raise ValueError('Use nearest/bilinear interpolation and zeros/border padding.')
    return node('warp_affine', (image, inverse), (*image.shape[:2], *size),
                coordinates='pixel_centers', mapping='output_to_input', interpolation=interpolation,
                padding=padding, nearest_ties='even')
