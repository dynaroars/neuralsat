from ...common.registry import Registry


strategies = Registry('search exploration')


@strategies.register('disabled')
def disabled(task, policy, settings, budget, splits, engine):
    # Enter ordinary branch-and-bound without exploratory frontiers.
    return engine(task, policy, settings, budget, splits)


from . import trees, diverse
