from math import prod
from fractions import Fraction
from beartype import beartype
from ....common.registry import Registry
from .form import Cell, Form


rules = Registry('Exact affine objective extraction')


@beartype
class Extractor:
    # Reuse exact affine forms while treating unsupported computations as ordinary graph terms.
    def __init__(self):
        # Initialize expression identity caches and the nonlinear term dictionary.
        self.cache, self.atoms = {}, {}

    def __call__(self, expression):
        # Dispatch affine expressions and reuse their forms across independently compiled cases.
        key = id(expression)
        if key not in self.cache:
            form = rules.entries.get(expression.operator, atom)(self, expression)
            inherited = (self.cache[id(value)][1].dependencies for value in expression.operands if id(value) in self.cache)
            form.dependencies = form.dependencies.union(*inherited)
            self.cache[key] = (expression, form)
        return self.cache[key][1]


@beartype
def atom(extractor, expression):
    # Preserve a computation as a graph term instead of assuming it is affine.
    key = id(expression)
    extractor.atoms[key] = expression
    return Form(expression.shape, tuple(Cell({(key, index): Fraction(1)}) for index in range(prod(expression.shape))), frozenset((key,)))
