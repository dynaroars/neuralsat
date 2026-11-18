from beartype import beartype
import torch
from torch.utils.checkpoint import checkpoint
from ..intervals.bounds import Bounds
from .slopes.independent import Independent
from ..propagation.crown import backward
from ...representation.wedges.identity import coordinate_objective
from ..optimization.policy import scope


@beartype
class IntermediateObjective:
    # Recompute one sparse intermediate objective chunk with its own trainable relaxation parameters.
    def __init__(self, graph, name, positions, bounds, settings, domain, allocation=None):
        # Select the objective's ancestors and allocate only its requested positive and negative rows.
        self.graph = graph.ancestors((name,))
        self.name, self.positions, self.domain, self.settings = name, positions, domain, settings
        self.bound_names = (*graph.inputs, *(node.name for node in self.graph.nodes))
        self.objective = coordinate_objective(bounds[name], positions, settings)
        allocation = Independent(graph, name, positions, bounds, settings, domain, None) if allocation is None else allocation
        self.layout = allocation.allocate(self.graph, name, positions, bounds, self.objective)
        self.state = self.layout.state
        self.slope_names = tuple(self.state.slope)
        self.parameters = list(self.state.slope.values())
        self.checkpoint = settings.joint_checkpoint

    def evaluate(self, bounds):
        # Recompute the chunk while checkpointing saved backward activations when configured.
        arguments = (*self.parameters, *(endpoint for name in self.bound_names
                                        for endpoint in (bounds[name].lower, bounds[name].upper)))
        if self.checkpoint and torch.is_grad_enabled():
            return checkpoint(self.compute, *arguments, use_reentrant=False)
        return self.compute(*arguments)

    def compute(self, *arguments):
        # Reconstruct the current interval tensors and propagate this chunk's sparse identity rows.
        count = len(self.slope_names)
        state = self.layout.select(self.slope_names, arguments[:count])
        endpoints = arguments[count:]
        bounds = {name: Bounds.from_validated(endpoints[2*index], endpoints[2*index+1])
                  for index, name in enumerate(self.bound_names)}
        with scope(self.settings):
            return backward(self.graph, bounds, {self.name: self.objective}, state, domain=self.domain).lower

    def project(self, seen=None):
        # Project each shared parameter bank only once across all intermediate chunks.
        seen = set() if seen is None else seen
        for node in self.graph.nodes:
            value = self.state.slope.get(node.name)
            if value is not None and id(value) not in seen:
                self.layout.project(node, value)
                seen.add(id(value))
