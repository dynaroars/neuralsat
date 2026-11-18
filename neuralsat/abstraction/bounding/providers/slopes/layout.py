from dataclasses import dataclass, field
from beartype import beartype
from ....representation.state.relaxation import BoundState
from ....representation.slopes.view import SlopeView


@beartype
@dataclass
class ParameterRows:
    # Associate trainable parameter banks with the objective rows selected by one chunk.
    state: BoundState
    indices: dict
    features: dict = field(default_factory=dict)

    def select(self, names, values):
        # Gather shared objective rows while preserving gradients into their common leaf parameters.
        return BoundState({name: self.__select(name, value) for name, value in zip(names, values, strict=True)})

    def __select(self, name, value):
        # Compose registered source compression with optional target-row sharing.
        if name in self.features:
            return self.features[name].view(value, self.indices.get(name))
        return value if name not in self.indices else SlopeView(value, self.indices[name])

    def project(self, node, value):
        # Project compact feature banks through their capability while preserving dense operator projection.
        if node.name in self.features:
            self.features[node.name].project(value)
        else:
            node.operator.project_slope(value)
