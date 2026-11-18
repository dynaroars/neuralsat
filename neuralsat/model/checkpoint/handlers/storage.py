import torch
from beartype import beartype
from ..registry import quantization_schemes
from ..source import StoredParameter, Quantization


@quantization_schemes.register(None)
@beartype
def plain(value: torch.Tensor) -> StoredParameter:
    # Preserve the original dtype and values of an unquantized parameter tensor.
    if value.layout != torch.strided or value.is_complex():
        raise NotImplementedError('Parameter storage requires a dense real tensor adapter.')
    return StoredParameter(value.detach().clone(), None)


@quantization_schemes.register(*((scheme, dtype) for scheme in (torch.per_tensor_affine, torch.per_tensor_symmetric)
                                for dtype in (torch.qint8, torch.quint8, torch.qint32)))
@beartype
def per_tensor(value: torch.Tensor) -> StoredParameter:
    # Preserve the tensor-wide quantization scale and zero point.
    metadata = Quantization(str(value.qscheme()), value.dtype,
                            torch.tensor(value.q_scale(), dtype=torch.float64),
                            torch.tensor(value.q_zero_point(), dtype=torch.int64), None)
    return StoredParameter(value.int_repr().clone(), metadata)


@quantization_schemes.register(*((scheme, dtype) for scheme in (torch.per_channel_affine, torch.per_channel_symmetric,
                                                              torch.per_channel_affine_float_qparams)
                                for dtype in (torch.qint8, torch.quint8, torch.qint32)))
@beartype
def per_channel(value: torch.Tensor) -> StoredParameter:
    # Preserve per-channel quantization scales, zero points, and channel axis.
    metadata = Quantization(str(value.qscheme()), value.dtype,
                            value.q_per_channel_scales().clone(), value.q_per_channel_zero_points().clone(),
                            value.q_per_channel_axis())
    return StoredParameter(value.int_repr().clone(), metadata)
