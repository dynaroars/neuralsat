from dataclasses import dataclass
import torch
from ...abstraction.bounding.relational.blocks import blocks
from ...abstraction.bounding.relational.sector import IncrementalSector
from ...abstraction.bounding.intervals.bounds import Bounds
from ...abstraction.constraints.quadratic.graph import extract
from ...abstraction.bounding.problems.candidate import CandidateResult
from .quadratic import QuadraticCertificate
from .polynomial import PolynomialCertificate


@dataclass(frozen=True)
class DifferenceCertificate:
    # Bind a shared-model difference objective to its sector matrices and input caps.
    matrices: tuple[torch.Tensor, ...]
    objective: torch.Tensor
    cap: torch.Tensor

    def optimize(self, budget, settings, target, warm_state=None):
        # Run the shared sector optimizer with the stored matrices, objective, and difference caps.
        result = IncrementalSector(self.matrices, self.objective, self.cap, settings).optimize(budget, target)
        return CandidateResult(result.upper, result)


def difference_certificate(builder, left, right, coefficient, domain, objective_factory=None):
    # Match two outputs of the same model with explicit couplings on every input.
    left_name, right_name = builder.expressions[id(left)], builder.expressions[id(right)]
    for key, executions in builder.executions.items():
        model = builder.models[key]
        for a in executions:
            for b in executions:
                if a is b:
                    continue
                outputs = [name for name in model.outputs if a[name] == left_name and b[name] == right_name]
                if not outputs:
                    continue
                inputs, caps, lowers, uppers = {}, [], [[], []], [[], []]
                for name in model.inputs:
                    pairs = [pair for pair in domain.couplings if {pair.left, pair.right} == {a[name], b[name]}]
                    if not pairs:
                        return ()
                    x, y = builder.inputs[a[name]], builder.inputs[b[name]]
                    for side, value in enumerate((x, y)):
                        lowers[side].append(value.lower.flatten())
                        uppers[side].append(value.upper.flatten())
                    lo, hi = torch.minimum(x.lower, y.lower), torch.maximum(x.upper, y.upper)
                    inputs[name] = Bounds(lo, hi)
                    # Limit each input difference by both the merged box width and its distance budget.
                    caps.append(torch.minimum(hi-lo, pairs[0].epsilon).flatten(1))
                try:
                    matrices, objective = blocks(model.graph, inputs, outputs[0], coefficient)
                except NotImplementedError:
                    return ()
                cap = torch.cat(caps, -1)
                candidates = [DifferenceCertificate(matrices, objective, cap)]
                if objective_factory is not None and builder.settings.quadratic_enabled:
                    graph = extract(model.graph, inputs, outputs[0], builder.settings.intermediate_chunk_size)
                    candidates.append(QuadraticCertificate(graph, objective_factory(graph), cap,
                                      tuple(torch.cat(values) for values in lowers),
                                      tuple(torch.cat(values) for values in uppers)))
                coordinates = cap.numel()+sum(matrix.shape[0] for matrix in matrices)
                if builder.settings.polynomial_enabled and 2*coordinates <= builder.settings.polynomial_max_coordinates:
                    candidates.insert(1, PolynomialCertificate(model.graph, inputs, outputs[0], coefficient, cap))
                return tuple(candidates)
    return ()
