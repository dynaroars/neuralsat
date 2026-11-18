from beartype import beartype
from ....common.registry import Registry


policies = Registry('optimization start')


@policies.register('warm')
@beartype
def warm(state, best):
    # Keep the inherited relaxation parameters as the optimizer's starting point.
    return state


@policies.register('best')
@beartype
def best(state, retained):
    # Start each objective from the warm or fresh parameters that produced its stronger baseline.
    for target, source in ((state.slope, retained.slope), (state.beta, retained.beta)):
        for name, value in source.items():
            target[name].copy_(value)
    return state
