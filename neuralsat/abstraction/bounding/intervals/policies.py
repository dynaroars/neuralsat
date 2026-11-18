from beartype import beartype
import torch
from ....common.registry import Registry
from .bounds import Bounds
from .propagation import propagate


policies = Registry('probe intervals')


@beartype
class Fixed:
    # Restore inherited intervals for trial branches and child optimization under explicit split restrictions.
    def intervals(self, graph, inputs, cache):
        # Restore cached graph enclosures and intersect input domains without another forward pass.
        values = {node.name: cache.restore(node.name) for node in graph.nodes}
        values.update({name: cache.interval(name, value) for name, value in inputs.items()})
        return values

    def combine(self, crown, interval):
        # Use the affine prediction when explicitly requesting probes with inherited intervals.
        return crown


@beartype
class Propagated:
    # Tighten trial intervals and retain direct interval certificates when ranking candidate branches.
    def intervals(self, graph, inputs, cache):
        # Recompute graph intervals under the candidate partition and inherited enclosures.
        return propagate(graph, inputs, cache)

    def combine(self, crown, interval):
        # Keep the stronger of affine and interval candidate predictions.
        return torch.maximum(crown, interval)


policies.register('fixed')(Fixed())
policies.register('propagated')(Propagated())
