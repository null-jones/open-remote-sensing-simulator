"""Puts the built Web Studio (``studio/dist``) into the wheel, as ``orss/studio_dist``.

A wheel without the pages serves an API and no interface, so building one fails unless that is
asked for. An editable install (``uv sync`` in a checkout) is not affected: the server there
reads ``studio/dist`` itself.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from hatchling.builders.hooks.plugin.interface import BuildHookInterface

WITHOUT_STUDIO = "ORSS_WHEEL_WITHOUT_STUDIO"
_FONT_LICENCE = "studio/src/ui/fonts/OFL.txt"


class StudioPages(BuildHookInterface):  # type: ignore[type-arg]
    """The build hook of the wheel and the sdist."""

    def initialize(self, version: str, build_data: dict[str, Any]) -> None:
        if version == "editable":
            return
        root = Path(self.root)
        pages = root / "studio" / "dist"
        built = (pages / "index.html").is_file()
        noticed = (pages / "THIRD-PARTY-NOTICES.txt").is_file()
        sdist = self.target_name == "sdist"
        if not built:
            # The sdist is built without the pages too; a wheel made from it then fails here.
            if sdist or os.environ.get(WITHOUT_STUDIO) == "1":
                return
            raise RuntimeError(
                "The Web Studio is not built (no studio/dist/index.html), so this wheel would "
                "have no interface. Run `mise run studio-setup` and `mise run studio-build`, "
                f"then build again. For a wheel without the Studio, never a release, set "
                f"{WITHOUT_STUDIO}=1."
            )
        if not noticed:
            raise RuntimeError(
                "studio/dist has no THIRD-PARTY-NOTICES.txt, so the pages may not be passed on. "
                "Build the Studio again with `mise run studio-build`."
            )
        build_data["force_include"][str(pages)] = "studio/dist" if sdist else "orss/studio_dist"
        # the font in the pages may only be passed on with its licence
        licence = root / _FONT_LICENCE
        target = _FONT_LICENCE if sdist else "orss/studio_dist/OFL.txt"
        build_data["force_include"][str(licence)] = target
