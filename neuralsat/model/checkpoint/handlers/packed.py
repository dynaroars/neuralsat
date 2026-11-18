from collections.abc import Mapping
import torch
from torch.ao.nn import quantized
from beartype import beartype
from ..registry import parameter_tensors


@parameter_tensors.register(quantized.Conv1d)
@parameter_tensors.register(quantized.Conv2d)
@parameter_tensors.register(quantized.Conv3d)
@parameter_tensors.register(quantized.ConvTranspose1d)
@parameter_tensors.register(quantized.ConvTranspose2d)
@parameter_tensors.register(quantized.ConvTranspose3d)
@beartype
def affine(module: torch.nn.Module) -> Mapping[str, torch.Tensor]:
    # Extract packed affine weights and bias as stored parameter representations.
    values = {'weight': module.weight(), 'bias': module.bias()}
    return {name: value for name, value in values.items() if value is not None}


@parameter_tensors.register(quantized.Linear)
@beartype
def linear(module: quantized.Linear) -> Mapping[str, torch.Tensor]:
    # Extract the packed linear layer's weights and optional bias.
    values = affine(module)
    if values['weight'].dtype != module._packed_params.dtype:
        raise NotImplementedError('This packed Linear format needs a storage adapter; unpacked values change its word dtype.')
    return values


@parameter_tensors.register(quantized.Embedding)
@parameter_tensors.register(quantized.EmbeddingBag)
@beartype
def embedding(module: torch.nn.Module) -> Mapping[str, torch.Tensor]:
    # Extract packed embedding parameters with their stored quantization metadata.
    return {'weight': module.weight()}
