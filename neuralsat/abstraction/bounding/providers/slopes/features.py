from beartype import beartype
import torch
from .....common.registry import Registry
from ....representation.slopes.features import FeatureMap
from .feature_layout import FeatureLayout
from .feature_rules import selected


policies = Registry('intermediate slope source features')


@beartype
class Dense:
    # Preserve every source-feature parameter in the existing operator-defined layout.
    def __init__(self, settings):
        # Retain the parameter dtype used by the shared optimizer.
        self.settings = settings

    def initialize(self, node, bounds, rows):
        # Allocate and validate the operator's complete parameter tensor for the requested objective rows.
        value = node.operator.initialize_slope(tuple(bounds[parent] for parent in node.parents), rows)
        if value is None:
            return None, None
        if value.shape[:2] != (bounds[node.name].lower.shape[0], rows):
            raise ValueError('Relaxation parameters must start with batch and objective axes.')
        return value.to(getattr(torch, self.settings.slope_dtype)).detach().clone(), None


@beartype
class Unstable:
    # Reuse immutable initially unstable source-feature unions across every chunk of an intermediate target.
    def __init__(self, settings):
        # Initialize the dense fallback and a per-source selection cache independent of later bound tightening.
        self.settings, self.dense = settings, Dense(settings)
        self.selections = {}

    def initialize(self, node, bounds, rows):
        # Allocate compact parameters directly without creating a full objective-by-source tensor first.
        if node.name not in self.selections:
            self.selections[node.name] = self.__selection(node, bounds)
        selection = self.selections[node.name]
        if selection is None:
            return self.dense.initialize(node, bounds, rows)
        initial, mapping = selection
        if mapping.indices.numel() == 0:
            return None, None
        value = initial.expand(-1, rows, -1).clone()
        layout = FeatureLayout(mapping, torch.arange(rows, device=value.device), node.operator)
        return value, layout

    def __selection(self, node, bounds):
        # Compress only registered inactive-feature patterns whose retained fraction meets the configured cutoff.
        inputs = tuple(bounds[parent] for parent in node.parents)
        mask = selected(node.operator, inputs)
        if mask is None:
            return None
        indices = mask.reshape(mask.shape[0], -1).any(0).nonzero().flatten()
        if indices.numel() > self.settings.intermediate_slope_feature_sparsity*mask[0].numel():
            return None
        initial = node.operator.initialize_slope(inputs, 1)
        if initial is None or initial.shape[:2] != (mask.shape[0], 1) or initial.shape[2:] != mask.shape[1:]:
            raise ValueError('A source-feature capability must match the operator parameter layout.')
        value = initial.reshape(initial.shape[0], 1, -1).index_select(2, indices).to(getattr(torch, self.settings.slope_dtype)).detach()
        return value, FeatureMap(indices, tuple(initial.shape[2:]), initial.shape[0])


policies.register('dense')(Dense)
policies.register('unstable')(Unstable)
