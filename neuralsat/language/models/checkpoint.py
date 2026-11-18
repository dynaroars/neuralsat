from collections.abc import Mapping
from pathlib import Path
import torch
from beartype import beartype

from .network import Network, Port
from ...model.checkpoint import load_checkpoint


@beartype
def from_quantized(network_type: type[Network], path: str | Path, *, model: torch.nn.Module,
                   inputs: Mapping[str, Port | tuple[int, ...]],
                   outputs: Mapping[str, Port | tuple[int, ...]]) -> Network:
    # Bind a checkpoint state dictionary to a separately supplied model definition.
    source = load_checkpoint(path, model=model)
    values = {name: parameter.storage for name, parameter in source.parameters.items()}
    ports = {name: Port(tuple(value.shape), str(value.dtype).removeprefix('torch.'))
             for name, value in values.items()}
    return network_type(source.path.stem, inputs=inputs, outputs=outputs, source=source,
                        parameters=ports, parameter_values=values)
