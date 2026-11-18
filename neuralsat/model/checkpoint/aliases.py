from collections.abc import Mapping
from functools import singledispatch
import torch
from beartype import beartype
from .registry import stored_parameter


@singledispatch
@beartype
def identical(left: object, right: object) -> bool:
    # Compare aliased checkpoint values through their registered storage representations.
    return type(left) is type(right) and left == right


@identical.register(torch.Tensor)
@beartype
def tensor(left: torch.Tensor, right: object) -> bool:
    # Compare aliased tensors including their storage type and value metadata.
    if not isinstance(right, torch.Tensor) or left.dtype != right.dtype or left.shape != right.shape:
        return False
    a, b = stored_parameter(left), stored_parameter(right)
    equal = torch.equal(a.storage.contiguous().reshape(-1).view(torch.uint8).cpu(),
                        b.storage.contiguous().reshape(-1).view(torch.uint8).cpu())
    if a.quantization is None or b.quantization is None:
        return equal and a.quantization is b.quantization
    return (equal and a.quantization.scheme == b.quantization.scheme and a.quantization.axis == b.quantization.axis
            and tensor(a.quantization.scale, b.quantization.scale)
            and tensor(a.quantization.zero_point, b.quantization.zero_point))


@identical.register(tuple)
@identical.register(list)
@beartype
def sequence(left: tuple | list, right: object) -> bool:
    # Compare corresponding entries in two aliased state sequences.
    return type(left) is type(right) and len(left) == len(right) and all(
        identical(a, b) for a, b in zip(left, right, strict=True))


@identical.register(Mapping)
@beartype
def mapping(left: Mapping, right: object) -> bool:
    # Compare matching keys and values in two aliased state mappings.
    return isinstance(right, Mapping) and left.keys() == right.keys() and all(
        identical(left[key], right[key]) for key in left)


@beartype
def validate_aliases(model: torch.nn.Module, state: Mapping) -> None:
    # Reject inconsistent values assigned to checkpoint entries sharing the same storage.
    tensors, modules = {}, {}
    values = (*model.named_parameters(remove_duplicate=False), *model.named_buffers(remove_duplicate=False))
    for name, value in values:
        if name not in state:
            continue
        previous = tensors.setdefault(id(value), name)
        __validate(state, previous, name)
    for prefix, module in model.named_modules(remove_duplicate=False):
        if id(module) not in modules:
            modules[id(module)] = prefix
            continue
        previous = modules[id(module)]
        for name in module.state_dict():
            __validate(state, __qualify(previous, name), __qualify(prefix, name))


@beartype
def __qualify(prefix: str, name: str) -> str:
    # Combine module and parameter names into a checkpoint state key.
    return '.'.join(part for part in (prefix, name) if part)


@beartype
def __validate(state: Mapping, left: str, right: str) -> None:
    # Check that values assigned to shared parameter storage agree.
    if left != right and not identical(state[left], state[right]):
        raise ValueError(f'Checkpoint entries {left!r} and {right!r} disagree for shared model storage.')
