"""Which datasets a class is made of: the labels and shares used by the pack metadata, the
per-run view and the sampler."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from typing import Protocol

__all__ = ["class_dataset_counts", "class_dataset_shares", "dataset_label"]


class _HasDataset(Protocol):
    @property
    def class_name(self) -> str: ...
    @property
    def collection_id(self) -> str: ...
    @property
    def dataset_id(self) -> str | None: ...


def dataset_label(collection_id: str, dataset_id: str | None) -> str:
    """The name of a dataset in reports: ``"<collection>/<dataset id>"``, or
    ``"<collection>/(no dataset)"`` for a spectrum whose row names no dataset. Datasets are
    distinguished within a collection, so two collections that reuse an id are two datasets."""
    return f"{collection_id}/{dataset_id if dataset_id is not None else '(no dataset)'}"


def class_dataset_counts(records: Iterable[_HasDataset]) -> dict[str, dict[str, int]]:
    """``{class: {dataset label: number of spectra}}``, classes and labels sorted."""
    counts: dict[str, Counter[str]] = {}
    for record in records:
        label = dataset_label(record.collection_id, record.dataset_id)
        counts.setdefault(record.class_name, Counter())[label] += 1
    return {name: dict(sorted(c.items())) for name, c in sorted(counts.items())}


def class_dataset_shares(records: Iterable[_HasDataset]) -> dict[str, dict[str, dict[str, float]]]:
    """``{class: {dataset label: {"spectra": n, "share": n / spectra in the class}}}``.

    The share is the probability that a draw of the class uniformly over its spectra comes
    from the dataset; hierarchical sampling gives every dataset the same probability instead.
    """
    shares: dict[str, dict[str, dict[str, float]]] = {}
    for name, counts in class_dataset_counts(records).items():
        total = sum(counts.values())
        shares[name] = {
            label: {"spectra": n, "share": n / total} for label, n in counts.items()
        }
    return shares
