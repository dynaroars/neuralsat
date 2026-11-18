from beartype import beartype
import torch
from ...common.registry import Registry
from ...common.discovery import discover
from .base import Operator

factories = Registry('PyTorch operator conversion')
register = factories.register


@beartype
def from_module(module: torch.nn.Module) -> Operator:
    # Resolve the abstract operator registered for a PyTorch module type.
    discover(__package__+'.torch')
    return factories.resolve(type(module))(module)
