from importlib import import_module
from functools import cache
from pkgutil import walk_packages
from beartype import beartype


@cache
@beartype
def discover(package: str) -> None:
    # Import owned extension modules so their registrations become available.
    module = import_module(package)
    for entry in sorted(walk_packages(module.__path__, package+'.', onerror=__failed), key=__name):
        import_module(entry.name)


@beartype
def __name(entry) -> str:
    # Extract a discovered module's import name.
    return entry.name


@beartype
def __failed(package: str) -> None:
    # Propagate extension-import failures rather than silently skipping broken implementations.
    raise ImportError(f'Cannot load extension package {package}.')
