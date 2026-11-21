from beartype import beartype
import torch
from ...constraints.domains.box import BoxDomain
from .halfspaces import Halfspaces, endpoints, objective_matrix
from .dual import dual_coefficients


@beartype
class ClippedDomain(BoxDomain):
    # Intersect a base support domain with affine halfspaces while retaining its existing support bound.
    def __init__(self, base: BoxDomain, halfspaces: Halfspaces, *, input_names: tuple[str, ...], objective_chunk: int):
        # Store scoped halfspaces and the maximum number of simultaneously concretized objectives.
        if objective_chunk <= 0:
            raise ValueError('Complete clipping requires positive objective chunks.')
        self.base, self.halfspaces, self.objective_chunk = base, halfspaces, objective_chunk
        self.input_names = input_names

    @property
    def signature(self):
        # Avoid grouping independently scoped halfspace domains into the same batch.
        return (type(self), self.base.signature, id(self.halfspaces))

    def feasible(self, bounds):
        # Combine base feasibility with contradictions detected by individual halfspace minima.
        bounds = {name: bounds[name] for name in self.input_names}
        lower, upper = endpoints(bounds)
        matrix = self.halfspaces.matrix(bounds)
        minimum = (matrix.clamp(min=0)*lower[:, None]+matrix.clamp(max=0)*upper[:, None]).sum(-1)
        return self.base.feasible(bounds) & ~((minimum+self.halfspaces.bias) > 0).any(1)

    def empty(self, bounds):
        # Report whether any batched input domain has a proved infeasibility.
        return bool((~self.feasible(bounds)).any())

    def minimum(self, wedges, bounds):
        # Improve base support using constrained box duals without weakening coupled-domain bounds.
        bounds = {name: bounds[name] for name in self.input_names}
        baseline = self.base.minimum(wedges, bounds)
        if not wedges or self.halfspaces.bias.shape[1] == 0:
            return baseline
        objective = objective_matrix(wedges, bounds)
        matrix = self.halfspaces.matrix(bounds)
        lower, upper = endpoints(bounds)
        results = []
        for start in range(0, objective.shape[1], self.objective_chunk):
            coefficients, intercept = dual_coefficients(objective[:, start:start+self.objective_chunk], matrix,
                                                        self.halfspaces.bias, lower, upper)
            transformed, offset = {}, 0
            for name, interval in bounds.items():
                count = interval.lower[0].numel()
                transformed[name] = coefficients[:, :, offset:offset+count].reshape(
                    *coefficients.shape[:2], *interval.lower.shape[1:])
                offset += count
            results.append(self.base.minimum(transformed, bounds)+intercept)
        improved = torch.cat(results, dim=1)
        improved = torch.where(torch.isfinite(improved), improved, baseline)
        return torch.maximum(baseline, improved)
