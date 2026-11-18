from dataclasses import dataclass
from beartype import beartype
import torch
from ...abstraction.bounding.polynomial.engine import difference_bound
from ...abstraction.bounding.problems.candidate import CandidateResult


@beartype
@dataclass(frozen=True)
class PolynomialCertificate:
    # Bind a generic graph-difference objective to the shared batched polynomial engine.
    graph: object
    inputs: dict
    output: str
    objectives: object
    cap: torch.Tensor

    def optimize(self, budget, settings, target, warm_state=None):
        # Bound objective chunks while preserving a previous certificate for any unfinished rows.
        from ...abstraction.bounding.intervals.propagation import propagate
        values = propagate(self.graph, self.inputs)
        reference = values[self.output].lower
        rows = self.objectives.chunks(reference, settings.polynomial_objective_chunk)
        bounds = []
        for row in rows:
            if budget.expired:
                bounds.append(reference.new_full((row.shape[1],), torch.inf))
                continue
            coefficients = row.flatten(2)
            result = difference_bound(self.graph, self.inputs, coefficients, -coefficients,
                                      self.cap, settings=settings, output=self.output)
            bounds.append(result.upper[0])
        return CandidateResult(torch.cat(bounds), warm_state)
