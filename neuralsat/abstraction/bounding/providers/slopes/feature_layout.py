from dataclasses import dataclass
from beartype import beartype
import torch
from ....representation.slopes.features import FeatureMap, FeatureSlopeView
from .feature_rules import project


@beartype
@dataclass
class FeatureLayout:
    # Associate a compact source map with one parameter bank's default row order and projection rule.
    mapping: FeatureMap
    rows: torch.Tensor
    operator: object

    def view(self, value, rows=None):
        # Combine optional target-row sharing with the immutable compressed source-feature map.
        return FeatureSlopeView(value, self.rows if rows is None else rows, self.mapping)

    def project(self, value):
        # Preserve the operator's admissible relaxation domain on compact scalar parameters.
        project(self.operator, value)
