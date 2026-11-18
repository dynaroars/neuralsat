from beartype import beartype
from math import isfinite
from dataclasses import replace
from ..core.expression import Expression
from ..specification import Specification
from .submission import collect
from ...settings import DEFAULTS, Settings
from ...common.precision import scope as precision_scope


@beartype
class Solver:
    # Maintain incremental assertions and execute registered quantity optimization.
    def __init__(self, *, timeout: int | float | None = DEFAULTS.timeout, device: str = DEFAULTS.device,
                 settings: Settings = DEFAULTS) -> None:
        # Create an incremental assertion session with explicit solver settings and no retained result.
        if timeout is not None and (type(timeout) is bool or not isfinite(timeout) or timeout <= 0):
            raise ValueError('Timeout must be finite and positive.')
        self.timeout = timeout
        self.device = device
        self.settings = replace(settings, timeout=None if timeout is None else float(timeout), device=device)
        self.__result = None
        self.__assertions: list[Expression] = []
        self.__imports: list[Specification] = []
        self.__symbols: dict[str, Expression] = {}
        self.__names: list[str] = []
        self.__scopes: list[tuple[int, int, int]] = []

    def add(self, *constraints: object) -> None:
        # Collect explicit assertions and invalidate bounds from the previous specification.
        addition = collect(constraints, self.__symbols)
        self.__names.extend(name for name in addition.symbols if name not in self.__symbols)
        self.__symbols.update(addition.symbols)
        self.__assertions.extend(addition.assertions)
        self.__imports.extend(addition.imports)
        self.__result = None

    def push(self) -> None:
        # Record assertion and declaration lengths for a later incremental rollback.
        self.__scopes.append((len(self.__assertions), len(self.__imports), len(self.__names)))

    def pop(self, count: int = 1) -> None:
        # Restore assertions and symbol identities to the requested earlier solver scope.
        if type(count) is not int or not 0 <= count <= len(self.__scopes):
            raise ValueError('Cannot pop more scopes than were pushed.')
        for _ in range(count):
            assertions, imports, names = self.__scopes.pop()
            del self.__assertions[assertions:]
            del self.__imports[imports:]
            for name in self.__names[names:]:
                del self.__symbols[name]
            del self.__names[names:]
        self.__result = None

    def optimize(self, expression: Expression, *, target: int | float | None = None):
        # Bind the requested quantity to current assertions and run the shared optimization driver.
        from ...solver.optimize import run
        from .assertions import symbols
        # Bind the objective to the current assertions without adding a target constraint.
        declared = symbols((expression,), existing=self.__symbols, declared=self.__symbols)
        specification = Specification(*self.__assertions, symbols=declared, imports=tuple(self.__imports))
        self.__result = None
        with precision_scope(self.settings.allow_tf32):
            self.__result = run(expression, specification, self.settings, target)
        return self.__result

    @property
    def upperbound(self):
        # Return a copy of the retained global upper bound for the current solver state.
        if self.__result is None or not hasattr(self.__result, 'upperbound'):
            raise RuntimeError('No optimization result is available for this session.')
        # Return a copy so callers cannot modify the retained solver bound.
        return self.__result.upperbound.clone()

    @property
    def assertions(self) -> tuple[Expression, ...]:
        # Return the validated Boolean assertions associated with this object or submission.
        return tuple(self.__assertions)

    @property
    def specification(self) -> Specification:
        # Return an immutable snapshot of the session's assertions and declarations.
        return Specification(*self.__assertions, symbols=self.__symbols, imports=tuple(self.__imports))

    @property
    def lowerbound(self):
        # Return the retained verification bound for the current assertion session.
        if self.__result is None or not hasattr(self.__result, 'lowerbound'):
            raise RuntimeError('No verification result is available for this session.')
        return self.__result.lowerbound.clone()

    def check(self) -> str:
        # Execute the shared feasibility search and retain its status and validated assignment.
        from ...solver.verification import run
        self.__result = None
        with precision_scope(self.settings.allow_tf32):
            self.__result = run(self.specification, self.settings)
        return self.__result.status

    def model(self):
        # Return independent copies of a witness validated against the current assertions.
        if self.__result is None or getattr(self.__result, 'status', None) != 'sat':
            raise RuntimeError('No validated SAT result is available.')
        return {name: value.clone() for name, value in self.__result.assignment.items()}

    def reason_unknown(self) -> str:
        # Explain why the latest feasibility search did not establish a definitive result.
        if self.__result is None or getattr(self.__result, 'status', None) != 'unknown':
            raise RuntimeError('No unknown verification result is available.')
        return self.__result.reason
