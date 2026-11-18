from dataclasses import dataclass
from itertools import islice
from beartype import beartype
from .affine import Extractor
from .affine.arithmetic import broadcast
from .formula import cases
from ..domains.inference import infer, leaves, EmptyDomain, couplings
from ..domains.views import predicate
from ..domains.checks import combine
from ..domains.memo import CompilationMemo
from ...language.specification import Specification


class CompilationTimeout(TimeoutError):
    # Indicate that uncompiled Boolean cases still lack a covering bound.
    pass


@beartype
@dataclass
class Clause:
    # Retain one exact conjunctive objective together with its input box and original boundary checks.
    inputs: dict
    rows: tuple
    strict: tuple
    atoms: dict
    checks: tuple
    domain: object

    @property
    def signature(self):
        # Group only identical computation identities with matching named input feature shapes.
        return (tuple(sorted(self.atoms)), tuple((name, tuple(value.lower.shape[1:])) for name, value in self.inputs.items()),
                self.domain.signature)


@beartype
def compile_clause(expressions, imports, extractor, settings, memo=None):
    # Extract exact affine margins while preserving nonlinear expressions as graph terms.
    specification = Specification(*expressions, imports=imports)
    inputs = infer(specification, settings, memo)
    rows, strict, checks = [], [], []
    dependencies = set()
    for expression in leaves(specification.assertions):
        absorbed = predicate(expression, memo)
        if absorbed is not None:
            checks.append(absorbed)
            continue
        order = {'<': (0, 1), '<=': (0, 1), '>': (1, 0), '>=': (1, 0), '=': (0, 1)}[expression.operator]
        left, right = (extractor(expression.operands[index]) for index in order)
        dependencies.update(left.dependencies | right.dependencies)
        for a, b in zip(broadcast(left, expression.shape), broadcast(right, expression.shape), strict=True):
            row = a.plus(b.scaled(-1))
            rows.append(row)
            strict.append(expression.operator in ('<', '>'))
            if expression.operator == '=':
                rows.append(row.scaled(-1))
                strict.append(False)
    identities = dependencies | {identity for row in rows for identity, _ in row.terms}
    return Clause(inputs, tuple(rows), tuple(strict), {identity: extractor.atoms[identity] for identity in identities}, combine(checks, memo), couplings(specification, settings))


@beartype
def groups(specification, settings, budget):
    # Stream bounded groups of cases whose exact symbolic computations can share one graph evaluation.
    stream = iter(cases(specification.formula))
    memo = CompilationMemo(settings)
    while True:
        selected = tuple(islice(stream, settings.search_batch_size))
        if not selected:
            return
        extractor, grouped = Extractor(), {}
        for expressions in selected:
            if budget.expired:
                raise CompilationTimeout('Uncompiled specification cases exceed the deadline.')
            try:
                clause = compile_clause(expressions, specification.imports, extractor, settings, memo)
            except EmptyDomain:
                continue
            grouped.setdefault(clause.signature, []).append(clause)
        yield from grouped.values()
