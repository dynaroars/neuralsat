from dataclasses import dataclass
from beartype import beartype
import torch
from ...domains.inference import domain_rules, constants
from ...domains.views import view


@dataclass(frozen=True)
class IntervalRule:
    # Extract input interval limits from an oriented symbolic comparison.
    order: tuple[int, int]
    equality: bool = False

    def __call__(self, expression, intervals, settings):
        # Intersect oriented symbol comparisons with the current inferred input limits.
        left, right = (expression.operands[index] for index in self.order)
        self.__upper(left, right, intervals, settings)
        self.__lower(right, left, intervals, settings)
        if self.equality:
            self.__upper(right, left, intervals, settings)
            self.__lower(left, right, intervals, settings)

    def __upper(self, variable, value, intervals, settings):
        # Intersect a direct symbolic upper limit with its existing input interval.
        target = view(variable)
        if target is not None and value.operator in ('constant', 'tensor_constant'):
            shape = torch.broadcast_shapes(variable.shape, value.shape)
            indices = target[1].expand(shape).flatten().to(intervals[target[0]][1].device)
            upper = intervals[target[0]][1].flatten()
            limits = constants(value, settings, 'upper').expand(shape).flatten()
            upper.scatter_reduce_(0, indices, limits, reduce='amin', include_self=True)

    def __lower(self, variable, value, intervals, settings):
        # Intersect a direct symbolic lower limit with its existing input interval.
        target = view(variable)
        if target is not None and value.operator in ('constant', 'tensor_constant'):
            shape = torch.broadcast_shapes(variable.shape, value.shape)
            indices = target[1].expand(shape).flatten().to(intervals[target[0]][0].device)
            lower = intervals[target[0]][0].flatten()
            limits = constants(value, settings, 'lower').expand(shape).flatten()
            lower.scatter_reduce_(0, indices, limits, reduce='amax', include_self=True)


domain_rules.register('<', '<=')(IntervalRule((0, 1)))
domain_rules.register('>', '>=')(IntervalRule((1, 0)))
domain_rules.register('=')(IntervalRule((0, 1), True))


@domain_rules.register('constant')
@beartype
def truth(expression, intervals, settings):
    # Recognize a false Boolean assertion as an empty input domain before graph construction.
    from ...domains.inference import EmptyDomain
    if expression.sort == 'Bool' and expression.value is False:
        raise EmptyDomain('The asserted formula is false.')
