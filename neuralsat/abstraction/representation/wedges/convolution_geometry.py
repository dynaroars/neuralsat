from beartype import beartype
from math import prod
import torch
from .geometry import Geometry, current


@beartype
def topology(wedge, operator, bounds):
    # Reuse integer convolution coordinates while recomputing all values and gradients on every call.
    indices = wedge.tensor.indices()
    key = (indices.data_ptr(), indices._version, tuple(indices.shape), indices.stride(), indices.device,
           tuple(wedge.tensor.shape), wedge.feature_shape, tuple(bounds.lower.shape[1:]),
           tuple(operator.weight.shape), operator.stride, operator.padding, operator.dilation, operator.groups)
    cache = current()
    cached = None if cache is None else cache.get(key)
    if cached is not None:
        return cached
    result = __build(wedge, operator, bounds)
    if cache is not None:
        cache.put(key, result)
    return result


@beartype
def __build(wedge, operator, bounds):
    # Construct sorted unique input coordinates and a reduction map for duplicate convolution contributions.
    source = wedge.tensor.indices()
    batch, row, index = source
    channels, height, width = wedge.feature_shape
    output_channel = index//(height*width)
    y, x = index//width % height, index % width
    per_group, kh, kw = operator.weight.shape[1:]
    local = torch.arange(per_group, device=index.device)
    ky, kx = torch.meshgrid(torch.arange(kh, device=index.device), torch.arange(kw, device=index.device), indexing='ij')
    input_channels, ih, iw = bounds.lower.shape[1:]
    channel = output_channel[:, None, None, None]//(channels//operator.groups)*per_group+local[None, :, None, None]
    iy = y[:, None, None, None]*operator.stride[0]-operator.padding[0]+ky[None, None]*operator.dilation[0]
    ix = x[:, None, None, None]*operator.stride[1]-operator.padding[1]+kx[None, None]*operator.dilation[1]
    features = (channel*ih*iw+iy*iw+ix).expand(-1, per_group, kh, kw)
    valid = ((iy >= 0) & (iy < ih) & (ix >= 0) & (ix < iw)).expand_as(features)
    width = input_channels*ih*iw
    rows = wedge.tensor.shape[1]
    linear = ((batch*rows+row)[:, None, None, None]*width+features)[valid]
    unique, reduction = torch.unique(linear, sorted=True, return_inverse=True)
    positions = torch.stack((unique//(rows*width), unique//width % rows, unique % width))
    entries = torch.arange(index.numel(), device=index.device)[:, None, None, None].expand_as(features)[valid]
    kernel = torch.arange(prod(operator.weight.shape[1:]), device=index.device).reshape(1, per_group, kh, kw)
    weights = (output_channel[:, None, None, None]*kernel.numel()+kernel).expand_as(features)[valid]
    return Geometry(source, positions, entries, weights, reduction, output_channel)
