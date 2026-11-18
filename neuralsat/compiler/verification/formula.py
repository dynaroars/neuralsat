from itertools import product
from math import prod
from beartype import beartype
from ...common.registry import Registry
from ...language.core.expression import Expression, And, Or, Not
from ...language.tensor.reductions import All, Any as __any
from .selection import element

rules = Registry('Verification Boolean cases')
negations = {'<': '>=', '<=': '>', '>': '<=', '>=': '<'}


@beartype
def cases(expression, negated=False):
    # Stream conjunctive cases without materializing the Cartesian product of disjunctions.
    yield from rules.resolve(expression.operator)(expression, negated)


@beartype
def conjunction(expressions, prefix=()):
    # Extend one conjunctive case at a time through successive Boolean expressions.
    if not expressions:
        yield prefix
        return
    stack, parts = [iter(cases(expressions[0]))], []
    while stack:
        try:
            clause = next(stack[-1])
        except StopIteration:
            stack.pop()
            if parts:
                parts.pop()
            continue
        if len(stack) == len(expressions):
            yield prefix+tuple(item for part in (*parts, clause) for item in part)
        else:
            parts.append(clause)
            stack.append(iter(cases(expressions[len(stack)])))


@rules.register('constant')
@beartype
def literal(expression, negated):
    # Emit one empty clause for true and no clauses for false.
    if bool(expression.value) != negated:
        yield ()


@rules.register('not')
@beartype
def negate(expression, negated):
    # Push logical negation toward scalar comparison predicates.
    yield from cases(expression.operands[0], not negated)


@rules.register('and', 'or')
@beartype
def connect(expression, negated):
    # Apply De Morgan's rule before streaming conjunctions or alternative cases.
    operands = tuple(Not(value) for value in expression.operands) if negated else expression.operands
    conjunctive = (expression.operator == 'and') != negated
    if conjunctive:
        yield from conjunction(operands)
    else:
        for value in operands:
            yield from cases(value)


@rules.register('<', '<=', '>', '>=', '=')
@beartype
def comparison(expression, negated):
    # Retain strict comparison semantics while orienting negated comparisons exactly.
    if negated and expression.operator == '=':
        a, b = expression.operands
        yield from cases(Or(a < b, a > b))
        return
    result = Expression(negations[expression.operator], expression.operands, sort='Bool', shape=expression.shape) if negated else expression
    yield (All(result) if result.shape else result,)


@rules.register('all', 'any')
@beartype
def reduction(expression, negated):
    # Expand Boolean reductions lazily and retain vector conjunctions when they need no case split.
    value = expression.operands[0]
    universal = (expression.operator == 'all') != negated
    if prod(value.shape) == 0:
        if universal:
            yield ()
        return
    if universal and value.operator in ('<', '<=', '>', '>=', '=') and not negated:
        yield (expression,)
        return
    distributed = {'all': 'and', 'any': 'or'}
    if value.operator == distributed[expression.operator] and not negated:
        reduced = tuple({'all': All, 'any': __any}[expression.operator](operand) for operand in value.operands)
        yield from cases({'all': And, 'any': Or}[expression.operator](*reduced))
        return
    elements = (element(value, index) for index in product(*(range(size) for size in value.shape)))
    if universal:
        yield from conjunction(tuple(Not(item) if negated else item for item in elements))
    else:
        for item in elements:
            yield from cases(item, negated)
