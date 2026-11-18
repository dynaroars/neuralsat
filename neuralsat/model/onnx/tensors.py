from beartype import beartype
import onnx
from onnx import numpy_helper
import torch
from ...settings import Settings


@beartype
def tensor(value: onnx.TensorProto, settings: Settings) -> torch.Tensor:
    # Decode an ONNX tensor on the configured device while retaining its declared numeric type.
    result = torch.from_numpy(numpy_helper.to_array(value).copy()).to(settings.device)
    if result.is_floating_point():
        return result.to(getattr(torch, settings.dtype))
    return result


@beartype
def shape(value: onnx.ValueInfoProto) -> tuple[int | str | None, ...]:
    # Extract a tensor's declared ONNX shape, including symbolic dimensions.
    if not value.type.HasField('tensor_type'):
        raise NotImplementedError(f'Non-tensor ONNX value {value.name!r} requires a value adapter.')
    return tuple(dimension(dim) for dim in value.type.tensor_type.shape.dim)


@beartype
def dimension(value: onnx.TensorShapeProto.Dimension) -> int | str | None:
    # Extract a declared ONNX dimension without replacing symbolic dimensions with guesses.
    fields = {'dim_value': value.dim_value, 'dim_param': value.dim_param, None: None}
    return fields[value.WhichOneof('value')]


@beartype
class Literal(torch.nn.Module):
    # Return a stored concrete tensor independently of the model input.
    def __init__(self, value: torch.Tensor):
        # Retain the constant tensor returned by this concrete graph stage.
        super().__init__()
        self.register_buffer('value', value.detach().clone())

    def forward(self) -> torch.Tensor:
        # Return the stored constant tensor for this graph stage.
        return self.value
