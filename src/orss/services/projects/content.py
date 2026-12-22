"""What a revision stores for a document, and what it means.

The **text** is what a person or a model wrote: kept with its comments and layout, with ``\\n``
line ends, a final newline and no byte-order mark. The **canonical form** is the YAML of the
validated document (fixed key order, defaults left out): equality, caching and provenance use
its SHA-256 (``content_hash``). Before a text is stored it is read back, and if it does not say
exactly what was validated, the canonical form is stored in its place.
"""

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass

from orss.services._common import has_invisible_characters
from orss.services.projects._store import (
    Layout,
    canonical_size_issue,
    head_revision,
    read_text,
)
from orss.services.projects.models import DocumentKind, IssueInfo
from orss.services.specs import scene_cache
from orss.services.specs.documents import AnySpec, TextFormat, check_text, dump_text
from orss.services.specs.layout import comment_lines
from orss.services.specs.serialization import MAX_DOCUMENT_BYTES, to_plain
from orss.specs.codes import IssueCode
from orss.specs.issues import Issue

__all__ = [
    "Content",
    "as_it_stands",
    "canonical_form",
    "comments_emptied_warning",
    "comments_lost_warning",
    "meaning_hash",
    "normalise_text",
    "prepare",
    "says",
]


@dataclass(frozen=True, slots=True)
class Content:
    """The text to store, the canonical form of what it says, and anything to tell the caller."""

    text: str
    canonical: str
    warnings: tuple[IssueInfo, ...] = ()


def meaning_hash(spec: AnySpec) -> str:
    """The ``content_hash`` of a document: SHA-256 of its canonical YAML."""
    return hashlib.sha256(dump_text(spec).encode("utf-8")).hexdigest()


def normalise_text(content: str | bytes) -> str:
    """``content`` (UTF-8) with ``\\n`` line ends, a final newline and no byte-order mark."""
    text = content.decode("utf-8") if isinstance(content, bytes) else content
    text = text.removeprefix("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    return text if text.endswith("\n") else text + "\n"


_JOINER = "\u200d"


def _hidden_character(kind: str, text: str, canonical: str) -> Issue | None:
    """An error for an invisible character that the canonical form does not have, so that
    comments and layout cannot carry what no value may (text that reads differently from what
    it says, or that only a program sees)."""
    found = [
        c for c in set(text) - set(canonical) if has_invisible_characters(c, keep_newlines=True)
    ]
    # A zero-width joiner holds an emoji together: allowed in comments, not elsewhere.
    if _JOINER in found and text.count(_JOINER) == sum(
        line.count(_JOINER) for line in comment_lines(text)
    ):
        found.remove(_JOINER)
    if found:
        char = min(found, key=text.index)
        line = text.count("\n", 0, text.index(char)) + 1
        return Issue(
            kind,
            "",
            IssueCode.INVALID_UNICODE,
            f"line {line} holds the control, zero-width, bidirectional or otherwise invisible "
            f"character U+{ord(char):04X}; remove it. The text is stored as written, comments "
            "included, so it may not hide anything",
            None,
            line,
        )
    return None


def comments_lost_warning(kind: str, why: str) -> IssueInfo:
    return IssueInfo.warning(
        kind,
        "comments_not_kept",
        f"{why}, so the canonical YAML is stored: the comments and layout of the text are not "
        "in the new revision (they are still in the earlier ones)",
    )


def comments_emptied_warning(kind: str) -> IssueInfo:
    return IssueInfo.warning(
        kind,
        "comments_not_kept",
        "a list or mapping was emptied, and the comments inside it are not in the new "
        "revision (they are still in the earlier ones)",
    )


def canonical_form(spec: AnySpec) -> str:
    """What the canonical YAML of ``spec`` is written from, as one comparable string: equal
    forms give equal YAML, and comparing forms is many times faster than writing it.

    :func:`dump_text` is a function of :func:`to_plain`'s data alone: of the order of the keys,
    the types of the values and how each float is written. JSON keeps all of these apart
    (``1`` and ``1.0``, ``0.0`` and ``-0.0``, ``true`` and ``1``).
    """
    return json.dumps(to_plain(spec))


def says(text: str, kind: DocumentKind, spec: AnySpec) -> bool:
    """Whether reading ``text`` back gives a document with the canonical form of ``spec``."""
    if len(text.encode("utf-8")) > MAX_DOCUMENT_BYTES:
        return False
    read = check_text(text, kind=kind).spec
    return read is not None and canonical_form(read) == canonical_form(spec)


def _has_comments(text: str) -> bool:
    return next(comment_lines(text), None) is not None


def _remember(kind: DocumentKind, text: str | bytes, canonical: str) -> None:
    if kind == "scene":
        scene_cache.remember_canonical(text, canonical)


def as_it_stands(
    kind: DocumentKind, name: str, spec: AnySpec, read: AnySpec, text: str
) -> Content | None:
    """What to store for ``text``, whose reading ``read`` was validated, if it says ``spec``
    and can be stored as it stands; else ``None``, and :func:`prepare` decides."""
    if canonical_form(read) != canonical_form(spec):
        return None
    canonical = dump_text(spec)
    if canonical_size_issue(kind, name, canonical) is not None or normalise_text(text) != text:
        return None
    if _hidden_character(kind, text, canonical) is not None:
        return None
    _remember(kind, text, canonical)
    return Content(text, canonical)


def prepare(
    layout: Layout,
    kind: DocumentKind,
    name: str,
    spec: AnySpec | None,
    issues: list[Issue],
    content: str | bytes | Mapping[str, object] | object,
    text_format: TextFormat,
    *,
    patching: bool = False,
    edited: str | None = None,
) -> Content | None:
    """What to store for a validated document, or ``None`` after adding to ``issues`` why it
    cannot be stored (it did not validate, is too large, or hides a character).

    Args:
        content: what was validated: YAML or JSON text, or plain data.
        patching: ``content`` is the patched data of the current revision's document.
        edited: when patching, the edited text of the current revision; ``None`` if its layout
            could not be edited.
    """
    if spec is None:
        return None
    written = isinstance(content, str | bytes) and text_format == "yaml"
    # ``spec`` is what reading ``content`` gives if that is text, so what was written for the
    # same text before is what would be written now.
    remembered = None
    if written and edited is None and kind == "scene":
        assert isinstance(content, str | bytes)  # noqa: S101
        remembered = scene_cache.remembered_canonical(content)
    canonical = dump_text(spec) if remembered is None else remembered
    too_large = canonical_size_issue(kind, name, canonical)
    if too_large is not None:
        issues.append(too_large)
        return None
    head = head_revision(layout, kind, name)
    if written or edited is not None:
        source = content if edited is None else edited
        assert isinstance(source, str | bytes)  # noqa: S101
        text = normalise_text(source)
        hidden = _hidden_character(kind, text, canonical)
        if hidden is not None:
            issues.append(hidden)
            return None
        # Text that was validated as it stands needs no second reading.
        if text == content or says(text, kind, spec):
            _remember(kind, text, canonical)
            if written and edited is None:
                assert isinstance(content, str | bytes)  # noqa: S101
                _remember(kind, content, canonical)
            return Content(text, canonical)
        why = "the text would not read back as the document that was validated"
        lost = _has_comments(text)
    else:
        previous = None if head is None else read_text(layout, head)
        # What the current text means as it is read now: a default may have changed since it
        # was saved, and then the recorded hash is of another document.
        if previous is not None and says(previous, kind, spec):
            _remember(kind, previous, canonical)
            return Content(previous, canonical)
        why = (
            "the layout of the current text cannot be edited"
            if patching
            else "the document was given as data, which holds no comments"
        )
        lost = previous is not None and _has_comments(previous)
    warnings = (comments_lost_warning(kind, why),) if lost else ()
    return Content(canonical, canonical, warnings)
