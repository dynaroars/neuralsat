from beartype import beartype
import torch


@beartype
def align(*values: torch.Tensor) -> tuple[torch.Tensor, ...]:
    # Align operand tensor dimensions for broadcast arithmetic.
    if not values or len({value.shape[0] for value in values}) != 1:
        raise ValueError('Operands must share a verification batch size.')
    rank = max(value.ndim for value in values)
    return tuple(value.reshape(value.shape[0], *((1,)*(rank-value.ndim)), *value.shape[1:]) for value in values)


@beartype
def unbroadcast(value, shape):
    # Sum broadcast coefficient dimensions back to the original operand shape.
    target = (shape[0], value.shape[1], *((1,)*(value.ndim-len(shape)-1)), *shape[1:])
    return value.sum_to_size(target).reshape(shape[0], value.shape[1], *shape[1:])
