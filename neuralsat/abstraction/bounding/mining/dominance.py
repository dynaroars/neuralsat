from beartype import beartype
from ....common.registry import Registry


comparisons = Registry('conflict certificate dominance')


@comparisons.register('numeric')
@beartype
def numeric(new, old):
    # Preserve every objective's numeric certificate when removing a redundant clause.
    return bool((new >= old).all())


@comparisons.register('positive')
@beartype
def positive(new, old):
    # Preserve positive verification margins while allowing smaller positive numeric certificates.
    return bool(((new >= old) | ((new > 0) & (old > 0))).all())
