"""WP-1.16i: a change of the core's interface raises its version, and an outdated core says so.

The first test reads the sources of the boundary crate, so it runs without the core."""

import hashlib
import re
from pathlib import Path

from orss import rust_core

SOURCES = Path(__file__).resolve().parents[1] / "rust" / "python" / "src"
#: digest of the interface at each version of it. Add a line; never change one.
DIGESTS = {1: "b251b947888f820cd38e3dcab19d8e13b0dae49ea66f9070dcde9b643b344c2f"}


def _block(text: str, start: int) -> str:
    """From ``start`` to the brace that closes the first one after it."""
    depth = 0
    for at in range(text.index("{", start), len(text)):
        depth += {"{": 1, "}": -1}.get(text[at], 0)
        if depth == 0:
            return text[start : at + 1]
    raise AssertionError("unbalanced braces")


def interface(sources: dict[str, str]) -> str:
    """What Python sees of the boundary crate: the headers of its functions and methods, the
    rows its arguments are read from, and the names it reads and writes dictionaries by."""
    found: list[str] = []
    for name, raw in sorted(sources.items()):
        text = re.sub(r"//[^\n]*", "", raw)
        found += re.findall(r"\btype \w+(?:<[^=]*>)? =[^;]*;", text)
        found += re.findall(r"#\[pyfunction\][^{]*", text)
        found += re.findall(r"#\[pyclass[^{]*", text)
        for methods in re.finditer(r"#\[pymethods\]", text):
            found += re.findall(r"\bfn [^{]*", _block(text, methods.start()))
        found += re.findall(r'"[a-z_][a-zA-Z_0-9]*"', text)
        # defaults of methods and what the module registers
        found += re.findall(r"#\[pyo3\(signature[^\]]*\]", text)
        found += re.findall(r"add_(?:function|class)\b[^;]*;", text)
        found.append(name)
    return "\n".join(" ".join(part.split()) for part in found)


def _sources() -> dict[str, str]:
    return {path.name: path.read_text(encoding="utf-8") for path in SOURCES.glob("*.rs")}


def _digest(sources: dict[str, str]) -> str:
    return hashlib.sha256(interface(sources).encode()).hexdigest()


def test_wp116i_a_change_of_the_interface_raises_its_version() -> None:
    """WP-1.16i: both constants agree, and the functions are those recorded for that number."""
    said = re.search(r"const INTERFACE_VERSION: u32 = (\d+);", _sources()["lib.rs"])
    assert said is not None
    assert int(said[1]) == rust_core.INTERFACE_VERSION == max(DIGESTS)
    assert _digest(_sources()) == DIGESTS[rust_core.INTERFACE_VERSION], (
        "the core's interface changed: raise INTERFACE_VERSION in rust/python/src/lib.rs and "
        "src/orss/rust_core.py, and record the new digest here"
    )


def test_wp116i_the_digest_sees_rows_arguments_and_keys() -> None:
    """WP-1.16i: a longer tuple, another argument or another key is a change; a comment or a
    body is not."""
    sources = _sources()
    before = _digest(sources)
    changes = {
        "lib.rs": ("type OctaveRow = (u64,", "type OctaveRow = (u64, u64,"),
        "tile.rs": ("fn occluded(&mut self,", "fn occluded(&mut self, more: u8,"),
        "scene.rs": ("fn hits_of", 'fn _x() { get_item("new_key") }\nfn hits_of'),
    }
    for name, (old, new) in changes.items():
        assert old in sources[name], name
        assert _digest({**sources, name: sources[name].replace(old, new, 1)}) != before, name
    more = {
        "tile.rs": ("noise_spectra", "noise_spectra=None"),
        "lib.rs": ("wrap_pyfunction!(uniform, m)", "wrap_pyfunction!(uniform2, m)"),
    }
    for name, (old, new) in more.items():
        assert old in sources[name], name
        assert _digest({**sources, name: sources[name].replace(old, new, 1)}) != before, name
    body = sources["lib.rs"].replace("let points = ", "let  points = ")
    assert _digest({**sources, "lib.rs": "// a note\n" + body}) == before
