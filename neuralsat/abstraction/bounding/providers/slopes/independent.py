from beartype import beartype
from ....representation.state.relaxation import BoundState
from .features import policies as feature_policies
from .layout import ParameterRows
from . import policies


@beartype
class Independent:
    # Allocate separate relaxation rows for every selected coordinate and bound direction.
    def __init__(self, graph, name, positions, bounds, settings, domain, budget):
        # Retain the initialization settings without probing coefficient layouts.
        self.settings = settings
        self.features = feature_policies.resolve(settings.intermediate_slope_feature_policy)(settings)

    def allocate(self, graph, name, positions, bounds, objective):
        # Preserve the existing per-chunk parameter allocation without shared objective rows.
        state, layouts = BoundState(), {}
        for node in graph.nodes:
            value, layout = self.features.initialize(node, bounds, positions.numel()*2)
            if value is not None:
                state.slope[node.name] = value
                if layout is not None:
                    layouts[node.name] = layout
        return ParameterRows(state, {}, layouts)


policies.register('independent')(Independent)
