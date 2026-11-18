from dataclasses import dataclass
from beartype import beartype
import torch
from .box import BoxDomain
from ...representation.wedges.state import dense


@beartype
@dataclass(frozen=True)
class Coupling:
    # Record an elementwise distance limit between two named graph inputs.
    left: str
    right: str
    epsilon: torch.Tensor


@beartype
class CoupledDomain(BoxDomain):
    # Concretize affine coefficients over disjoint coupled input pairs and remaining boxes.
    def __init__(self, couplings: tuple[Coupling, ...]):
        # Validate disjoint input pairs and finite nonnegative distance limits.
        self.couplings = couplings
        names = [name for pair in couplings for name in (pair.left, pair.right)]
        if len(set(names)) != len(names):
            raise ValueError('Analytical pair support requires disjoint input pairs.')
        if any(not torch.isfinite(pair.epsilon).all() or (pair.epsilon < 0).any() for pair in couplings):
            raise ValueError('Coupled distances must be finite and nonnegative.')

    @property
    def signature(self):
        # Group only domains with identical input pairings and distance parameters.
        return (type(self), tuple((pair.left, pair.right, str(pair.epsilon.dtype), tuple(pair.epsilon.shape),
                                  tuple(pair.epsilon.flatten().tolist())) for pair in self.couplings))

    def minimum(self, wedges, bounds):
        # Minimize paired input terms jointly and unpaired terms over independent boxes.
        remaining, result = dict(wedges), 0
        for pair in self.couplings:
            active = [remaining[name] for name in (pair.left, pair.right) if name in remaining]
            if not active:
                continue
            prototype = dense(active[0])
            left = dense(remaining.pop(pair.left, torch.zeros_like(prototype)))
            right = dense(remaining.pop(pair.right, torch.zeros_like(prototype)))
            result = result + self.__pair(left, right, bounds[pair.left], bounds[pair.right], pair.epsilon)
        return result + super().minimum(remaining, bounds)

    def empty(self, bounds):
        # Detect box pairs whose coordinatewise separation exceeds their distance limit.
        return bool((~self.feasible(bounds)).any())

    def feasible(self, bounds):
        # Identify nonempty coupled boxes independently for every queued subproblem.
        valid = super().feasible(bounds)
        for pair in self.couplings:
            separated = ((bounds[pair.left].lower > bounds[pair.right].upper + pair.epsilon)
                         | (bounds[pair.right].lower > bounds[pair.left].upper + pair.epsilon))
            valid &= ~separated.unsqueeze(-1).flatten(1).any(1)
        return valid

    def __pair(self, a, b, left, right, epsilon):
        # Minimize paired affine terms over a box intersected with the distance strip.
        lx, ux, ly, uy = (value[:, None] for value in (left.lower, left.upper, right.lower, right.upper))
        epsilon = torch.broadcast_to(epsilon, left.lower.shape[1:])
        # Enumerate vertices of each box intersected with the strip |x-y| <= epsilon.
        candidates = []
        for x in (lx, ux):
            low, high = torch.maximum(ly, x - epsilon), torch.minimum(uy, x + epsilon)
            for y in (low, high):
                candidates.append(torch.where(low <= high, a*x + b*y, torch.inf))
        for y in (ly, uy):
            low, high = torch.maximum(lx, y - epsilon), torch.minimum(ux, y + epsilon)
            for x in (low, high):
                candidates.append(torch.where(low <= high, a*x + b*y, torch.inf))
        # Sum coordinatewise minima because the distance constraint separates by coordinate.
        return torch.stack(candidates).amin(0).unsqueeze(-1).flatten(2).sum(-1)
