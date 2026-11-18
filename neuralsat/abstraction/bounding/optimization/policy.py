from contextlib import contextmanager
from contextvars import ContextVar
from beartype import beartype
from ....settings import DEFAULTS, Settings
from ...representation.wedges.geometry import scope as geometry_scope
from ....common.precision import scope as precision_scope


__settings = ContextVar('abstraction_settings', default=DEFAULTS)


@beartype
def current() -> Settings:
    # Read the execution settings belonging to the current task's abstraction scope.
    return __settings.get()


@contextmanager
@beartype
def scope(settings: Settings):
    # Restore the previous execution policy after nested calls, failures, or successful completion.
    token = __settings.set(settings)
    try:
        with precision_scope(settings.allow_tf32), geometry_scope(settings.sparse_geometry_cache_bytes):
            yield settings
    finally:
        __settings.reset(token)
