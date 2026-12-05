from dataclasses import dataclass
from ...domains.inference import coupling_rules, constants
from ....abstraction.constraints.domains import Coupling


@dataclass(frozen=True)
class Distance:
    # Recognize explicit coordinatewise distance constraints for coupled-domain concretization.
    order: tuple[int, int]

    def __call__(self, expression, settings):
        # Extract a coordinatewise absolute-difference limit between two compatible input symbols.
        left, right = (expression.operands[index] for index in self.order)
        if left.operator != 'abs' or right.operator not in ('constant', 'tensor_constant'):
            return None
        difference = left.operands[0]
        if difference.operator != '-' or len(difference.operands) != 2:
            return None
        x, y = difference.operands
        if x.operator != 'symbol' or y.operator != 'symbol' or x.shape != y.shape or x.value == y.value:
            return None
        # Keep expanded tolerance axes as explicit guards when a coordinatewise input coupling cannot represent them.
        if expression.shape != x.shape:
            return None
        epsilon = constants(right, settings, 'upper')
        if (epsilon < 0).any():
            return None
        return Coupling(x.value, y.value, epsilon)


coupling_rules.register('<=', '<')(Distance((0, 1)))
coupling_rules.register('>=', '>')(Distance((1, 0)))
