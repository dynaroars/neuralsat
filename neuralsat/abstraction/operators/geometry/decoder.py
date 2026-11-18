from math import prod
import torch
from beartype import beartype
from ..fused import ExponentialBranches
from .expressions import decoder_expressions, size_basis
from ....settings import DEFAULTS, Settings


@beartype
class DecoderBranches(ExponentialBranches):
    # Construct the exponential branches of the box-decoder margin.
    def __init__(self, anchors: torch.Tensor, reference: torch.Tensor, threshold: torch.Tensor,
                 shape: tuple[int, ...], settings: Settings = DEFAULTS):
        # Build decoder branch expressions from anchors, reference boxes, and the IoU threshold.
        dtype = getattr(torch, settings.fused_dtype)
        anchors, reference, threshold = anchors.to(dtype=dtype), reference.to(dtype=dtype), threshold.to(dtype=dtype)
        if anchors.shape[-1:] != (4,) or reference.shape != (4,) or threshold.numel() != 1 or prod(shape) == 0:
            raise ValueError('Decoder bounds require anchors (..., 4), one reference box, and a scalar threshold.')
        anchors = torch.broadcast_to(anchors, (*shape, 4)).reshape(-1, 4)
        if not all(torch.isfinite(value).all() for value in (anchors, reference, threshold)):
            raise ValueError('Decoder geometry must be finite.')
        if (anchors[:, 2:] <= 0).any() or (reference[2:] <= reference[:2]).any() or not 0 <= threshold <= 1:
            raise ValueError('Decoder widths and reference area must be positive; the threshold must lie in [0, 1].')
        scale = (reference[2:]-reference[:2]).prod().expand(len(anchors))
        expression = decoder_expressions(anchors, reference, threshold)
        super().__init__(expression, shape, size_basis(anchors), scale, settings)
