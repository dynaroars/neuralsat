from beartype import beartype
from math import prod
from functools import singledispatch
from ...slopes.view import SlopeView, gather as gather_parameters
import torch
from .topology import positions


@beartype
def masked(coefficients, origins, feature_shape):
    # Zero local coefficients outside the represented feature tensor.
    _, valid = positions(origins, coefficients.shape, feature_shape)
    shape = (*valid.shape[:2], *((1,)*(coefficients.ndim-4)), *valid.shape[-2:])
    return torch.where(valid.reshape(shape), coefficients, 0.)


@singledispatch
@beartype
def gather(value, wedge, objective_rows=False):
    # Gather local interval or slope entries without materializing global objective matrices.
    batch, rows = wedge.shape[:2]
    features = prod(wedge.feature_shape[:-2])
    height, width = wedge.feature_shape[-2:]
    source_rows = rows if objective_rows else 1
    source = value.reshape(batch, source_rows, features, height*width).expand(batch, rows, features, -1)
    indices, valid = positions(wedge.origins, wedge.coefficients.shape, wedge.feature_shape)
    indices = indices.flatten(2)[:, :, None].expand(batch, rows, features, -1)
    result = source.gather(-1, indices).reshape_as(wedge.coefficients)
    shape = (*valid.shape[:2], *((1,)*(result.ndim-4)), *valid.shape[-2:])
    return torch.where(valid.reshape(shape), result, 0.)


@beartype
def materialize(wedge):
    # Scatter each local receptive field into its exact global objective coordinates.
    batch, rows = wedge.shape[:2]
    features = prod(wedge.feature_shape[:-2])
    height, width = wedge.feature_shape[-2:]
    indices, _ = positions(wedge.origins, wedge.coefficients.shape, wedge.feature_shape)
    indices = indices.flatten(2)[:, :, None].expand(batch, rows, features, -1)
    values = masked(wedge.coefficients, wedge.origins, wedge.feature_shape).reshape(batch, rows, features, -1)
    result = values.new_zeros(batch, rows, features, height*width).scatter_add(-1, indices, values)
    return result.reshape(wedge.shape)


@gather.register(SlopeView)
@beartype
def gather_slope(value, wedge, objective_rows=False):
    # Gather selected bank rows and local coordinates directly without allocating full objective-feature matrices.
    if not objective_rows:
        raise ValueError('Shared slope views carry explicit objective rows.')
    batch, rows = wedge.shape[:2]
    features = prod(wedge.feature_shape[:-2])
    height, width = wedge.feature_shape[-2:]
    indices, valid = positions(wedge.origins, wedge.coefficients.shape, wedge.feature_shape)
    channels = torch.arange(features, device=value.device)[None, None, :, None]
    coordinates = channels*(height*width)+indices.flatten(2)[:, :, None]
    result = gather_parameters(value, coordinates)
    result = result.reshape_as(wedge.coefficients)
    shape = (*valid.shape[:2], *((1,)*(result.ndim-4)), *valid.shape[-2:])
    return torch.where(valid.reshape(shape), result, 0.)
