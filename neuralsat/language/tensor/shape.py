from beartype import beartype
from math import prod


@beartype
def validate_shape(shape: tuple[int, ...]) -> None:
    # Require every declared tensor dimension to be a nonnegative integer.
    if not isinstance(shape, tuple) or any(type(size) is not int or size < 0 for size in shape):
        raise ValueError('Shapes must be tuples of nonnegative integer dimensions.')


@beartype
def broadcast(*shapes: tuple[int, ...]) -> tuple[int, ...]:
    # Compute a common tensor shape using elementwise broadcasting rules.
    result = ()
    for shape in shapes:
        validate_shape(shape)
        width = max(len(result), len(shape))
        left, right = (1,) * (width - len(result)) + result, (1,) * (width - len(shape)) + shape
        output = []
        for a, b in zip(left, right):
            if a != b and a != 1 and b != 1:
                raise ValueError(f'Cannot broadcast shapes {result} and {shape}.')
            output.append(b if a == 1 else a)
        result = tuple(output)
    return result


@beartype
def normalize_axis(axis: int, rank: int) -> int:
    # Convert a valid negative axis to its nonnegative tensor index.
    if type(axis) is not int or not -rank <= axis < rank:
        raise ValueError(f'Axis {axis!r} is outside rank {rank}.')
    return axis % rank


@beartype
def reduction_axes(axis: int | tuple[int, ...] | None, rank: int) -> tuple[int, ...]:
    # Normalize reduction axes and reject repeated or out-of-range dimensions.
    if axis is None:
        return tuple(range(rank))
    axes = axis if isinstance(axis, tuple) else (axis,)
    normalized = tuple(normalize_axis(item, rank) for item in axes)
    if len(set(normalized)) != len(normalized):
        raise ValueError('Reduction axes cannot repeat.')
    return normalized


@beartype
def reduction_shape(shape: tuple[int, ...], axis: int | tuple[int, ...] | None, keepdims: bool) -> tuple[int, ...]:
    # Compute the result shape after reducing the selected axes.
    axes = reduction_axes(axis, len(shape))
    return tuple(1 if i in axes else size for i, size in enumerate(shape) if keepdims or i not in axes)


@beartype
def reshape_shape(original: tuple[int, ...], requested: tuple[int, ...]) -> tuple[int, ...]:
    # Resolve an inferred dimension and verify that reshaping preserves element count.
    if any(type(size) is not int or size < -1 for size in requested) or requested.count(-1) > 1:
        raise ValueError('Reshape accepts nonnegative dimensions and at most one inferred dimension.')
    if -1 in requested:
        known = prod(size for size in requested if size != -1)
        if known == 0 or prod(original) % known:
            raise ValueError('Cannot infer the reshape dimension.')
        requested = tuple(prod(original) // known if size == -1 else size for size in requested)
    if prod(original) != prod(requested):
        raise ValueError('Reshape must preserve the number of elements.')
    return requested
