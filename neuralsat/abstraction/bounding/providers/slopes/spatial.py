from beartype import beartype
from math import prod
import torch
from ...propagation.crown import backward
from ....representation.state.relaxation import BoundState
from ...optimization.policy import scope
from .capability import spatial
from .independent import Independent
from .layout import ParameterRows
from . import policies


@beartype
class Spatial:
    # Share target spatial positions by sign and channel only along coefficient paths that remain local patches.
    def __init__(self, graph, name, positions, bounds, settings, domain, budget):
        # Build a target-wide compact channel map while preserving verification and model sample axes.
        self.settings, self.domain, self.budget = settings, domain, budget
        self.independent = Independent(graph, name, positions, bounds, settings, domain, budget)
        self.enabled = bounds[name].lower.ndim >= 4 and positions.numel() > settings.spatial_slope_threshold
        self.area = prod(bounds[name].lower.shape[-2:])
        self.groups = torch.unique(positions//self.area, sorted=True) if self.enabled else positions[:0]
        self.parameters, self.features = {}, {}

    def allocate(self, graph, name, positions, bounds, objective):
        # Allocate each source activation according to its observed patch or dense coefficient path.
        if not self.enabled or (self.budget is not None and self.budget.expired):
            return self.independent.allocate(graph, name, positions, bounds, objective)
        with scope(self.settings), torch.no_grad():
            result = backward(graph, bounds, {name: objective}, BoundState(), domain=self.domain)
            shared = {node.name for node in graph.nodes if spatial(node.operator, result.wedges.get(node.name))}
        del result
        channels = torch.searchsorted(self.groups, positions//self.area)
        rows = torch.cat((channels, channels+self.groups.numel()))
        state, indices, layouts = BoundState(), {}, {}
        for node in graph.nodes:
            share = node.name in shared
            value = self.parameters.get(node.name) if share else None
            if value is None:
                count = self.groups.numel()*2 if share else positions.numel()*2
                value, layout = self.independent.features.initialize(node, bounds, count)
                if value is None:
                    continue
                if share:
                    self.parameters[node.name] = value
                    self.features[node.name] = layout
            else:
                layout = self.features[node.name]
            if layout is not None:
                layouts[node.name] = layout
            state.slope[node.name] = value
            if share:
                indices[node.name] = rows
        return ParameterRows(state, indices, layouts)


policies.register('spatial')(Spatial)
