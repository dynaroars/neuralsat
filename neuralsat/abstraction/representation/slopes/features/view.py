from math import prod
from beartype import beartype
import torch
from ..view import SlopeView, materialize, gather
from .map import FeatureMap


@beartype
class FeatureSlopeView(SlopeView):
    # Reference selected objective rows and compressed source features through logical batch and coordinate maps.
    def __init__(self, bank: torch.Tensor, rows: torch.Tensor, features: FeatureMap,
                 batches=None, offsets=None, shape=None):
        # Preserve compact parameters while allowing model samples to expose different source-coordinate subsets.
        super().__init__(bank, rows)
        if bank.ndim != 3 or bank.shape[-1] != features.indices.numel() or features.indices.device != bank.device:
            raise ValueError('Compressed slope banks must match their source-feature map.')
        self.features = features
        self.batches = features.batches if batches is None else batches
        self.offsets = features.offsets if offsets is None else offsets
        self.feature_shape = features.shape if shape is None else shape

    @property
    def shape(self):
        # Expose the logical source tensor shape independently of compact storage and folded samples.
        return (self.batches.numel(), self.rows.numel(), *self.feature_shape)

    def detach(self):
        # Release bank gradients without losing logical source-coordinate mappings.
        return FeatureSlopeView(self.bank.detach(), self.rows, self.features, self.batches, self.offsets, self.feature_shape)

    def clone(self):
        # Copy the compact bank and preserve immutable coordinate metadata.
        return FeatureSlopeView(self.bank.clone(), self.rows.clone(), self.features, self.batches, self.offsets, self.feature_shape)

    def index_select(self, dimension, indices):
        # Select logical batches and objective rows lazily while retaining an exact dense feature-selection fallback.
        dimension = dimension+len(self.shape) if dimension < 0 else dimension
        if dimension == 0:
            return FeatureSlopeView(self.bank, self.rows, self.features, self.batches.index_select(0, indices),
                                    self.offsets.index_select(0, indices), self.feature_shape)
        if dimension == 1:
            return FeatureSlopeView(self.bank, self.rows.index_select(0, indices), self.features,
                                    self.batches, self.offsets, self.feature_shape)
        return materialize(self).index_select(dimension, indices)

    def merge(self):
        # Fold model samples using source offsets even when their compressed feature counts differ.
        size, *shape = self.feature_shape
        batches = self.batches[:, None].expand(-1, size).flatten()
        offsets = (self.offsets[:, None]+torch.arange(size, device=self.device)*prod(shape)).flatten()
        return FeatureSlopeView(self.bank, self.rows, self.features, batches, offsets, tuple(shape))


@gather.register(FeatureSlopeView)
@beartype
def gather_features(value, coordinates):
    # Gather only present source features and give absent stable coordinates exactly zero parameter gradients.
    batch, rows = coordinates.shape[:2]
    axes = (1,)*(coordinates.ndim-2)
    indices = value.features.lookup[coordinates+value.offsets.reshape(batch, 1, *axes)]
    if value.bank.shape[-1] == 0:
        return value.bank.new_zeros(coordinates.shape)+value.bank.sum()*0
    result = value.bank[value.batches.reshape(batch, 1, *axes), value.rows.reshape(1, rows, *axes), indices.clamp(min=0)]
    return torch.where(indices >= 0, result, 0.)


@materialize.register(FeatureSlopeView)
@beartype
def dense_features(value):
    # Reconstruct zero-filled stable coordinates only for tensor-based operator fallbacks.
    batch, rows = value.shape[:2]
    width = prod(value.feature_shape)
    coordinates = value.features.indices[None]-value.offsets[:, None]
    present = (coordinates >= 0) & (coordinates < width)
    parameters = value.bank[value.batches[:, None], value.rows[None, :]]
    parameters = torch.where(present[:, None], parameters, 0.)
    indices = coordinates.clamp(min=0, max=width-1)[:, None].expand(batch, rows, -1)
    return value.bank.new_zeros(batch, rows, width).scatter_add(2, indices, parameters).reshape(value.shape)
