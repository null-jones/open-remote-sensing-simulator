"""A server has imported everything its requests need before the first one arrives."""

import subprocess
import sys

_API = """
import json, sys
from starlette.testclient import TestClient
from orss.api.app import ServerSettings, create_app
app = create_app(ServerSettings(workspace=WORKSPACE))
ready = {m for m in sys.modules if m.startswith("orss")}
with TestClient(app, base_url="http://127.0.0.1") as client:
    v = "/api/v1"
    ok = [client.post(v + "/projects", json={"slug": "a", "name": "A"})]
    names = {"scene": "flat_site", "run": "flat_site_sentinel2"}
    for kind, name in names.items():
        ok.append(client.get(f"{v}/schemas/{kind}"))
        text = client.get(f"{v}/examples/{kind}/{name}").json()["text"]
        body = {"content": text, "base_revision": None}
        ok.append(client.put(f"{v}/projects/a/documents/{kind}/{name}", json=body))
    ok.append(client.get(f"{v}/projects/a/documents"))
assert [r.status_code < 300 for r in ok] == [True] * len(ok), [(r.status_code, r.text) for r in ok]
print(json.dumps(sorted(m for m in sys.modules if m.startswith("orss") and m not in ready)))
"""
_MCP = """
import json, sys
from orss.mcp.server import build_server
from orss.services.projects import Workspace
build_server(Workspace(WORKSPACE, create=True))
print(json.dumps(sorted({"orss.materials", "orss.services.geometry"} - set(sys.modules))))
"""


def _run(code: str, workspace: object) -> str:
    program = f"from pathlib import Path\nWORKSPACE = Path({str(workspace)!r})\n{code}"
    done = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    return done.stdout.strip().splitlines()[-1]


def test_no_module_is_first_imported_while_answering_an_http_request(tmp_path: object) -> None:
    """Two first requests importing one package at once both failed with a 500."""
    assert _run(_API, f"{tmp_path}/ws") == "[]"


def test_the_mcp_server_loads_everything_first(tmp_path: object) -> None:
    assert _run(_MCP, f"{tmp_path}/ws") == "[]"
