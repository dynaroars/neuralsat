from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
import torch
from beartype import beartype

from ...common.discovery import discover
from .registry import parameter_tensors, stored_parameter
from .source import Checkpoint
from .state import validate
from .aliases import validate_aliases


@beartype
def load_checkpoint(path: str | Path, *, model: torch.nn.Module) -> Checkpoint:
    # Validate stored parameters and load them into a copied model definition.
    path = Path(path)
    state = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(state, Mapping) or any(not isinstance(name, str) for name in state):
        raise TypeError('The checkpoint must contain a state dictionary with string keys.')
    copied = deepcopy(model)
    validate(copied.state_dict(), state, 'state_dict')
    discover(__package__+'.handlers')
    validate_aliases(copied, state)
    copied.load_state_dict(state, strict=True)
    copied.eval()
    parameters, aliases, modules, tensors = {}, {}, {}, {}
    for prefix, module in copied.named_modules(remove_duplicate=False):
        if id(module) not in modules:
            modules[id(module)] = parameter_tensors(module)
        for local_name, value in modules[id(module)].items():
            name = '.'.join(part for part in (prefix, local_name) if part)
            if id(value) in tensors:
                aliases[name] = tensors[id(value)]
                continue
            parameters[name] = stored_parameter(value)
            aliases[name] = tensors[id(value)] = name
    if not parameters:
        raise ValueError('No parameter storage was exposed; register a parameter adapter for this model.')
    return Checkpoint(path, copied, parameters, aliases)
