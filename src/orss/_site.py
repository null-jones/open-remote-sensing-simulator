"""The documentation on the web. A download holds no ``docs/`` folder, so what the program
prints or writes points here instead."""

__all__ = ["SITE_URL", "doc_url"]

SITE_URL = "https://elliej.dev/open-remote-sensing-simulator/"


def doc_url(page: str) -> str:
    """The address of the site's page built from ``docs/<page>``, for example
    ``doc_url("guides/datasets.md")``; a folder's ``README.md`` is the folder's address."""
    path, mark, anchor = page.partition("#")
    stem = path.removesuffix(".md")
    if stem.endswith("/README"):
        stem = stem.removesuffix("README").rstrip("/")
    return f"{SITE_URL}{stem}/{mark}{anchor}"
