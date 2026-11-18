from collections.abc import Callable
from dataclasses import dataclass
from beartype import beartype
from onnx import defs
from ...common.registry import Registry

handlers = Registry('ONNX handler')


@beartype
@dataclass(frozen=True)
class HandlerRegistration:
    # Register an ONNX handler for explicit operator, domain, and version keys.
    operator: str
    versions: tuple[int, ...]
    domain: str = ''

    def __call__(self, handler: Callable) -> Callable:
        # Bind an ONNX handler to all of its declared domain and version keys.
        return handlers.add(tuple((self.domain, self.operator, version) for version in self.versions), handler)


@beartype
def register(operator: str, versions: tuple[int, ...], domain: str = '') -> HandlerRegistration:
    # Prepare a registration while preserving explicit duplicate-key validation.
    return HandlerRegistration(operator, versions, domain)


@beartype
def resolve(domain: str, operator: str, version: int) -> Callable:
    # Return the registered implementation or report unsupported dispatch explicitly.
    schema_version = version
    if defs.has(operator, domain):
        schema_version = defs.get_schema(operator, version, domain).since_version
    return handlers.resolve((domain, operator, schema_version))
