"""Import, before a server answers anything, the modules that are otherwise imported on use.

Several packages export their contents lazily so that a command-line call stays quick. In a
server two first requests would then import the same package from two threads at once, and one
can see it half initialised (``ImportError: cannot import name ... from partially initialized
module``). Servers therefore call :func:`load_all` once, from one thread, before they listen.
"""

import importlib

__all__ = ["load_all"]

_LAZY_PACKAGES = (
    "orss.atmosphere",
    "orss.instrument",
    "orss.services",
    "orss.services.projects",
)
_IMPORTED_IN_FUNCTIONS = (
    "orss.atmosphere.sky",
    "orss.materials",
    "orss.materials.taxonomy",
    "orss.services.geometry",
    "orss.services.scene3d",
    "orss.services.specs.schema_export",
)


def load_all() -> None:
    """Import every module a request may need (under a second; free when called again).

    The renderer is not included: jobs run it in a process of their own."""
    for name in _IMPORTED_IN_FUNCTIONS:
        importlib.import_module(name)
    for name in _LAZY_PACKAGES:
        package = importlib.import_module(name)
        for export in package.__all__:
            getattr(package, export)
