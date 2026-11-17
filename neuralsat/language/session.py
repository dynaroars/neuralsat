from .specification import Specification


class Solver:
    def __init__(self, *, timeout: float | None = None, device: str = 'cuda') -> None:
        if timeout is not None and timeout <= 0:
            raise ValueError('Timeout must be positive.')
        self.timeout = timeout
        self.device = device
        self.__specifications: list[Specification] = []
        self.__scopes: list[int] = []

    def add(self, *constraints: object) -> None:
        specifications = tuple(value if isinstance(value, Specification) else Specification(value)
                               for value in constraints)
        Specification(*(assertion for spec in (*self.__specifications, *specifications) for assertion in spec.assertions))
        self.__specifications.extend(specifications)

    def push(self) -> None:
        self.__scopes.append(len(self.__specifications))

    def pop(self, count: int = 1) -> None:
        if type(count) is not int or not 0 <= count <= len(self.__scopes):
            raise ValueError('Cannot pop more scopes than were pushed.')
        for _ in range(count):
            del self.__specifications[self.__scopes.pop():]

    @property
    def specifications(self) -> tuple[Specification, ...]:
        return tuple(self.__specifications)

    def check(self) -> str:
        raise NotImplementedError('Symbolic sessions are available; verification requires the unimplemented core.')

    def model(self):
        raise RuntimeError('No validated SAT result is available.')

    def reason_unknown(self) -> str:
        raise RuntimeError('No solver result is available; check() has not run a verification core.')
