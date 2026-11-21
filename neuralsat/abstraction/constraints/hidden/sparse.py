from dataclasses import dataclass, field
from beartype import beartype
import torch
from ....common.registry import Registry
from .indicator import IndicatorTerm
from .incidence import prepare


representations = Registry('hidden constraint representation')
representations.add(('indicator',), IndicatorTerm)
representations.add(('value',), torch.Tensor.clone)


@beartype
@dataclass(frozen=True)
class HiddenCuts:
    # Store sparse, objective-local hidden inequalities with stable multiplier slots.
    name: str
    kind: str
    names: tuple[str, ...]
    shapes: tuple[tuple[int, ...], ...]
    data: dict[str, torch.Tensor]
    scope: str = 'objective'
    incidence: tuple = field(init=False, repr=False, compare=False)
    certified_floor: torch.Tensor = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        # Prepare immutable literal geometry once for all optimizer evaluations.
        object.__setattr__(self, 'incidence', prepare(self.data, self.names, self.shapes))
        excluded = self.data['active'] & (self.data['coefficient'] == 0).all(-1) & (self.data['rhs'] < 0)
        certificates = torch.where(excluded, self.data['certificate'], -torch.inf)
        neutral = certificates.new_full((*certificates.shape[:-1], 1), -torch.inf)
        floor = torch.cat((certificates, neutral), -1).amax(-1)
        object.__setattr__(self, 'certified_floor', floor)

    @property
    def nodes(self) -> tuple[str, ...]:
        # Include every referenced node even when it is outside the output's ancestors.
        return tuple(piece.name for piece in self.incidence)

    @property
    def rhs(self) -> torch.Tensor:
        # Expose the shared batch and cut axes used to allocate beta multipliers.
        return self.data['rhs'][:, 0]

    def terms(self, multiplier: torch.Tensor) -> tuple[dict, torch.Tensor]:
        # Scatter each objective's own active cut coefficients into its node wedges.
        weight = multiplier*self.data['active']
        representation = representations.resolve(self.kind)
        terms = {piece.name: representation(piece.evaluate(weight)) for piece in self.incidence}
        rhs = torch.where(self.data['active'], self.data['rhs'], 0.)
        return terms, -(weight*rhs).sum(-1)


@beartype
def allocate(prototype, capacity, literals):
    # Allocate fixed-size tensor columns so queue selection preserves cut and certificate identities.
    shape = (*prototype.shape, capacity)
    return {'node': torch.full((*shape, literals), -1, device=prototype.device, dtype=torch.long),
            'coordinate': torch.zeros((*shape, literals), device=prototype.device, dtype=torch.long),
            'coefficient': prototype.new_zeros((*shape, literals)), 'rhs': prototype.new_zeros(shape),
            'active': torch.zeros(shape, device=prototype.device, dtype=torch.bool),
            'certificate': prototype.new_full(shape, torch.inf)}
