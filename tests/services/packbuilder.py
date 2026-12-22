"""One process asking the pack cache for a small made-up pack, told what to do by files.

``python packbuilder.py <folder> <name>``: the source is ``folder/orss_synthetic.parquet``. A
build says ``building`` and goes on once ``folder/go`` exists. ``share <s>`` is what the cache
tells its caller while it builds or waits.
``folder/cancel-<name>`` makes the call give up.
"""

import sys
import time
from pathlib import Path

from orss.core import SpectralGrid
from orss.materials import build_pack
from orss.materials.pack import MaterialPack
from orss.materials.starter import load_starter_definition
from orss.materials.taxonomy import class_rule_requests
from orss.services.pack_cache import ShareCallback, cached_pack


class Cancelled(Exception):  # noqa: N818
    pass


def main() -> None:
    folder, name = Path(sys.argv[1]), sys.argv[2]
    source = folder / "orss_synthetic.parquet"
    said: set[str] = set()

    def say(text: str) -> None:
        if text not in said:
            said.add(text)
            sys.stdout.write(f"{text}\n")
            sys.stdout.flush()

    def build(tell: ShareCallback) -> MaterialPack:
        with (folder / "builds").open("a") as built:
            built.write(f"{name}\n")
        tell(0.5)
        say("building")
        while not (folder / "go").exists():
            time.sleep(0.01)
        request = load_starter_definition().request.model_copy(
            update={"class_rules": list(class_rule_requests())}
        )
        return build_pack([source], SpectralGrid.regular(400, 700, 10), request=request)

    def check() -> None:
        if (folder / f"cancel-{name}").exists():
            raise Cancelled

    try:
        pack = cached_pack(
            "reflectance",
            [source],
            build,
            progress=lambda share: say(f"share {share}"),
            check_cancelled=check,
        )
    except Cancelled:
        say("cancelled")
    else:
        say(f"got {pack.content_sha256}")


if __name__ == "__main__":
    main()
