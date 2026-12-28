"""The operations registry: named functions with typed parameters, results and cost estimates.

An operation is registered by import path (:class:`~orss.services.jobs.models.OperationSpec`),
never by object, because the process that runs it is a freshly spawned interpreter that
imports the code itself. Registering imports the paths at once and checks their shape, so a
mistake shows up at registration and not in a worker an hour later.
"""

import importlib
import inspect
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel

from orss.errors import OperationRegistrationError, UnknownOperationError
from orss.services.jobs.models import CostEstimate, OperationInfo, OperationSpec

__all__ = [
    "BUILTIN_SPECS",
    "DEFAULT_REGISTRY",
    "OperationRegistry",
    "ResolvedOperation",
    "import_object",
    "register_operation",
    "resolve_spec",
]

BUILTIN_SPECS: tuple[OperationSpec, ...] = (
    OperationSpec(
        name="test.sleep_count",
        function="orss.services.jobs.builtin:sleep_count",
        parameters="orss.services.jobs.builtin:SleepCountParameters",
        result="orss.services.jobs.builtin:SleepCountResult",
        estimator="orss.services.jobs.builtin:estimate_sleep_count",
        description=(
            "Test operation: counts steps with a pause between them, reporting progress; "
            "optionally ignores cancellation or writes one file per step."
        ),
    ),
    OperationSpec(
        name="test.fail",
        function="orss.services.jobs.builtin:fail",
        parameters="orss.services.jobs.builtin:FailParameters",
        result="orss.services.jobs.builtin:FailResult",
        description=(
            "Test operation: fails on purpose by raising, exiting with a status or killing "
            "its own process."
        ),
    ),
    OperationSpec(
        name="test.echo_inputs",
        function="orss.services.jobs.builtin:echo_inputs",
        parameters="orss.services.jobs.builtin:EchoInputsParameters",
        result="orss.services.jobs.builtin:EchoInputsResult",
        description="Test operation: returns the pinned inputs and output directory it was given.",
    ),
    OperationSpec(
        name="test.stress",
        function="orss.services.jobs.builtin:stress",
        parameters="orss.services.jobs.builtin:StressParameters",
        result="orss.services.jobs.builtin:StressResult",
        estimator="orss.services.jobs.builtin:estimate_stress",
        description="Test operation: produces very large, non-finite, noisy or hostile output.",
    ),
)
"""Operations that ship with the runner, for tests of the runner and of interfaces."""


def import_object(path: str) -> Any:
    """Import ``package.module:attribute`` (attribute may be dotted) and return the object.

    Raises:
        OperationRegistrationError: the module or attribute cannot be found.
    """
    module_name, _, attribute = path.partition(":")
    try:
        obj: Any = importlib.import_module(module_name)
    except ImportError as exc:
        raise OperationRegistrationError(
            f"cannot import module {module_name!r} (from {path!r}): {exc}. Give an importable "
            "'package.module:attribute' path"
        ) from exc
    for part in attribute.split("."):
        try:
            obj = getattr(obj, part)
        except AttributeError:
            raise OperationRegistrationError(
                f"module {module_name!r} has no attribute {attribute!r} (from {path!r})"
            ) from None
    return obj


@dataclass(frozen=True)
class ResolvedOperation:
    """An operation with its code imported."""

    spec: OperationSpec
    function: Callable[..., BaseModel]
    parameters_model: type[BaseModel]
    result_model: type[BaseModel]
    estimator: Callable[..., CostEstimate] | None
    admission: Callable[..., None] | None = None
    preflight: Callable[..., None] | None = None


def _model_class(path: str, role: str, *, setting: str, value: object) -> type[BaseModel]:
    obj = import_object(path)
    if not (isinstance(obj, type) and issubclass(obj, BaseModel)):
        raise OperationRegistrationError(f"{role} {path!r} must be a pydantic BaseModel class")
    if obj.model_config.get(setting) != value:
        raise OperationRegistrationError(
            f"{role} {path!r} must set model_config = ConfigDict({setting}={value!r}, ...)"
        )
    return obj


def resolve_spec(spec: OperationSpec) -> ResolvedOperation:
    """Import everything ``spec`` names and check its shape.

    Raises:
        OperationRegistrationError: a path does not resolve, a model is not a pydantic model
            with ``extra="forbid"`` (parameters) or ``frozen=True`` (result), the function is
            not callable with ``(parameters, context)``, or the estimator is not callable.
    """
    function = import_object(spec.function)
    if not callable(function):
        raise OperationRegistrationError(f"function {spec.function!r} is not callable")
    try:
        inspect.signature(function).bind(None, None)
    except TypeError:
        raise OperationRegistrationError(
            f"function {spec.function!r} must accept (parameters, context) as two positional "
            "arguments"
        ) from None
    parameters = _model_class(spec.parameters, "parameters model", setting="extra", value="forbid")
    result = _model_class(spec.result, "result model", setting="frozen", value=True)
    estimator = None
    if spec.estimator is not None:
        estimator = import_object(spec.estimator)
        if not callable(estimator):
            raise OperationRegistrationError(f"estimator {spec.estimator!r} is not callable")
    admission = None
    if spec.admit is not None:
        admission = import_object(spec.admit)
        if not callable(admission):
            raise OperationRegistrationError(f"admit {spec.admit!r} is not callable")
    preflight = None
    if spec.preflight is not None:
        preflight = import_object(spec.preflight)
        if not callable(preflight):
            raise OperationRegistrationError(f"preflight {spec.preflight!r} is not callable")
    return ResolvedOperation(spec, function, parameters, result, estimator, admission, preflight)


class OperationRegistry:
    """Name to operation mapping; :meth:`with_builtins` gives one with the test operations."""

    def __init__(self, specs: Iterable[OperationSpec] = ()) -> None:
        self._operations: dict[str, ResolvedOperation] = {}
        for spec in specs:
            self.register(spec)

    @classmethod
    def with_builtins(cls) -> "OperationRegistry":
        """A new registry holding :data:`BUILTIN_SPECS`."""
        return cls(BUILTIN_SPECS)

    def register(self, spec: OperationSpec, *, replace: bool = False) -> ResolvedOperation:
        """Register ``spec`` (imports and checks it first).

        Raises:
            OperationRegistrationError: see :func:`resolve_spec`, or the name is taken and
                ``replace`` is false.
        """
        resolved = resolve_spec(spec)
        if spec.name in self._operations and not replace:
            raise OperationRegistrationError(
                f"operation {spec.name!r} is already registered; pass replace=True to replace it"
            )
        self._operations[spec.name] = resolved
        return resolved

    def names(self) -> tuple[str, ...]:
        """Registered names, sorted."""
        return tuple(sorted(self._operations))

    def get(self, name: str) -> ResolvedOperation:
        """The operation called ``name``.

        Raises:
            UnknownOperationError: not registered; ``valid`` lists the registered names.
        """
        try:
            return self._operations[name]
        except KeyError:
            names = self.names()
            raise UnknownOperationError(
                f"unknown operation {name!r}; registered operations: "
                f"{', '.join(names) if names else '(none)'}",
                valid=names,
            ) from None

    def infos(self) -> tuple[OperationInfo, ...]:
        """Description of every operation, for interfaces to show."""
        return tuple(
            OperationInfo(
                name=name,
                description=op.spec.description,
                parameters_schema=op.parameters_model.model_json_schema(),
                result_schema=op.result_model.model_json_schema(),
                has_cost_estimate=op.estimator is not None,
                needs_run=op.spec.needs_run,
            )
            for name, op in sorted(self._operations.items())
        )


DEFAULT_REGISTRY = OperationRegistry()
"""The registry a :class:`~orss.services.jobs.JobRunner` uses unless given another. It starts
empty: the test operations are not offered to interfaces unless a registry from
:meth:`OperationRegistry.with_builtins` is passed."""


def register_operation(spec: OperationSpec, *, replace: bool = False) -> ResolvedOperation:
    """Register ``spec`` in :data:`DEFAULT_REGISTRY`."""
    return DEFAULT_REGISTRY.register(spec, replace=replace)
