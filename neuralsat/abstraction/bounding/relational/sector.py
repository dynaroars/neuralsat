from dataclasses import dataclass
from beartype import beartype
from ....common.budget import Budget
import torch
from ....settings import DEFAULTS, Settings


@beartype
def spectral(matrix: torch.Tensor, settings: Settings = DEFAULTS) -> torch.Tensor:
    # Rescale before computing the spectral norm to reduce intermediate magnitude extremes.
    scale = matrix.detach().abs().amax(dim=(-2, -1), keepdim=True).clamp(min=settings.sector_scale_floor)
    return torch.linalg.matrix_norm(matrix / scale, ord=2) * scale[..., 0, 0] * (1 + settings.sector_roundoff)


@beartype
@dataclass
class SectorResult:
    # Return the tightened incremental-sector upper bound and iteration count.
    upper: torch.Tensor
    iterations: int
    multipliers: tuple[torch.Tensor, ...] = ()
    input_weights: torch.Tensor | None = None


@beartype
class IncrementalSector:
    # Optimize diagonal sector multipliers for a shared affine-ReLU graph.
    def __init__(self, matrices: tuple[torch.Tensor, ...], objective: torch.Tensor, cap: torch.Tensor,
                 settings: Settings = DEFAULTS):
        # Convert sector data to the configured precision and allocate multiplier parameters.
        dtype = getattr(torch, settings.sector_dtype)
        matrices = tuple(value.to(dtype=dtype) for value in matrices)
        objective, cap = objective.to(dtype=dtype), cap.to(dtype=dtype)
        self.matrices, self.objective, self.cap, self.settings = matrices, objective, cap, settings
        # Allocate one positive multiplier distribution per input or activation block.
        sizes = [cap.shape[-1], *(matrix.shape[0] for matrix in matrices)]
        self.logits = [objective.new_zeros(objective.shape[0], size, requires_grad=True) for size in sizes]
        self.slack = objective.new_zeros(objective.shape[0], len(matrices), requires_grad=True)

    def distribution(self, value):
        # Map unconstrained logits to strictly positive simplex weights.
        floor = self.settings.sector_simplex_floor
        # Keep every simplex weight positive so reciprocal square roots remain defined.
        return value.softmax(-1) * (1-floor) + floor/value.shape[-1]

    def certificate(self):
        # Return the upper bound represented by the current sector multipliers.
        return self.components()[0]

    def components(self):
        # Bound the squared output difference by eliminating activation blocks backward.
        matrix = self.objective[:, None]
        factor = matrix.new_ones(matrix.shape[0])
        multipliers = []
        for index in reversed(range(len(self.matrices))):
            weight = self.matrices[index]
            width = weight.shape[0]
            scale = matrix.norm(dim=(-2, -1)).clamp(min=self.settings.sector_scale_floor)
            matrix = matrix / scale[:, None, None]
            factor = factor * scale
            previous, last = matrix[..., :-width], matrix[..., -width:]
            distribution = self.distribution(self.logits[index+1])
            floor = self.settings.sector_slack_floor
            slack = floor + (1-2*floor) * self.slack[:, index].sigmoid()
            eigenvalue = spectral(last / distribution[:, None].sqrt(), self.settings).square()
            # Choose sector multipliers that make the Schur pivot positive in exact arithmetic.
            diagonal = (eigenvalue / (2*slack))[:, None] * distribution
            diagonal = diagonal + self.settings.sector_scale_floor
            multipliers.append(diagonal*factor[:, None].square())
            remainder = 2*torch.diag_embed(diagonal) - last.transpose(-1, -2) @ last
            factorization = torch.linalg.cholesky((remainder + remainder.transpose(-1, -2))/2)
            # Eliminate the current activation difference into the preceding variables.
            cross = last.transpose(-1, -2) @ previous + diagonal[..., None] * weight
            propagated = torch.linalg.solve_triangular(factorization, cross, upper=False)
            matrix = torch.cat((previous, propagated), -2)
        distribution = self.distribution(self.logits[0])
        # Enclose the input difference box in a diagonal ellipsoid and bound its image.
        upper = factor * spectral(matrix * self.cap[:, None] / distribution[:, None].sqrt(), self.settings)
        return upper, tuple(reversed(multipliers)), distribution

    def optimize(self, budget: Budget, target: float | None = None) -> SectorResult:
        # Tighten the sector upper bounds with positive multipliers until the budget or target stops iteration.
        parameters = [*self.logits, self.slack]
        optimizer = torch.optim.Adam(parameters, lr=self.settings.sector_learning_rate)
        best = self.certificate().detach()
        saved = [value.detach().clone() for value in parameters]
        iteration = 0
        for iteration in range(self.settings.sector_iterations):
            if budget.expired or (target is not None and bool((best < target).all())):
                break
            optimizer.zero_grad(set_to_none=True)
            value = self.certificate()
            # Retain the smallest upper bound found independently for each objective.
            improved = value.detach() < best
            for retained, current in zip(saved, parameters, strict=True):
                mask = improved.reshape(-1, *((1,)*(current.ndim-1)))
                retained.copy_(torch.where(mask, current.detach(), retained))
            best = torch.minimum(best, value.detach())
            value.clamp(min=self.settings.sector_scale_floor).log().sum().backward()
            optimizer.step()
            with torch.no_grad():
                for parameter in self.logits:
                    parameter.clamp_(-self.settings.sector_logit_limit, self.settings.sector_logit_limit)
                self.slack.clamp_(-self.settings.sector_slack_limit, self.settings.sector_slack_limit)
        with torch.no_grad():
            improved = self.certificate() < best
            for retained, current in zip(saved, parameters, strict=True):
                mask = improved.reshape(-1, *((1,)*(current.ndim-1)))
                current.copy_(torch.where(mask, current, retained))
            upper, multipliers, weights = self.components()
        return SectorResult(upper, iteration, multipliers, weights)
