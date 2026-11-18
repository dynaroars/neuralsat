from dataclasses import dataclass
from beartype import beartype
import torch
from ...abstraction.constraints.quadratic.geometry import PairedGeometry
from ...abstraction.constraints.quadratic.graph import CutGraph
from ...abstraction.constraints.quadratic.objective import Objective
from ...abstraction.constraints.quadratic.problem import QuadraticProblem
from ...abstraction.bounding.problems.candidate import CandidateResult


@beartype
@dataclass(frozen=True)
class QuadraticCertificate:
    # Bind shared quadratic constraints to an affine objective and both original input boxes.
    graph: CutGraph
    objective: Objective
    cap: torch.Tensor
    lower: tuple[torch.Tensor, torch.Tensor]
    upper: tuple[torch.Tensor, torch.Tensor]

    def optimize(self, budget, settings, target, warm_state=None):
        # Tighten both quadratic constraint families together using the preceding sector bound as a seed.
        dtype = getattr(torch, settings.sector_dtype)
        geometry = PairedGeometry.build(self.graph.to(dtype), self.cap.to(dtype=dtype))
        objective = self.objective.to(dtype)
        prototype = objective.source_start
        reference = prototype.new_ones(prototype.shape[0]) if warm_state is None else warm_state.upper
        problem = QuadraticProblem(geometry, objective, tuple(value.to(dtype=dtype) for value in self.lower),
                                   tuple(value.to(dtype=dtype) for value in self.upper),
                                   reference, warm_state, settings)
        return CandidateResult(problem.optimize(budget, target), problem.state)
