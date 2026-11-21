from dataclasses import dataclass, replace
from beartype import beartype
import torch
from ..optimization.engine import optimize
from ...constraints.affine.score import identity


@beartype
@dataclass
class Context:
    # Share graph, objectives, constraints, and budgets across batched mining passes.
    graph: object
    bounds: dict
    objectives: dict
    constraints: tuple
    settings: object
    domain: object
    budget: object
    score: object
    stop: object = None

    @property
    def expired(self):
        # Stop auxiliary passes when their caller's execution budget expires.
        return self.budget is not None and self.budget.expired

    def bound(self, bounds=None, extra=(), warm=None, iterations=None, score=None, objectives=None, constraints=None, stop=None):
        # Invoke the shared optimizer without recursively starting another mining pass.
        iterations = self.settings.mining_keep_iterations if iterations is None else iterations
        configured = replace(self.settings, hidden_mining='disabled', slope_iterations=iterations,
                             branch_iterations=iterations, optimize_intermediate=False)
        return optimize(self.graph, self.bounds if bounds is None else bounds,
                        self.objectives if objectives is None else objectives,
                        (self.constraints if constraints is None else constraints)+extra,
                        settings=configured, domain=self.domain, budget=self.budget,
                        warm_state=warm, score=self.score if score is None else score, stop=stop)


@beartype
@dataclass
class CertifiedScore:
    # Restore excluded regions before comparing, retaining, or stopping on a cut-derived bound.
    original: object
    cuts: tuple

    def __call__(self, lower, state):
        # Cap each objective by certificates for the conflict cuts actually used by its multipliers.
        result = self.original(lower, state)
        for cut in self.cuts:
            used = (state.beta[cut.name] > 0) & cut.data['active']
            certificate = torch.where(used, cut.data['certificate'], torch.inf).amin(-1)
            result = torch.minimum(result, certificate)
        for cut in self.cuts:
            result = torch.maximum(result, cut.certified_floor)
        return result
