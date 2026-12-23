"""MCP server: a thin adapter over :mod:`orss.services` for language models.

* :mod:`orss.mcp.server`: the protocol server and its stdio and streamable HTTP transports.
* :mod:`orss.mcp.tools`: the tool list (argument models and one handler per tool).
* :mod:`orss.mcp.content`: the guide, examples, resources and prompts.
* :mod:`orss.mcp.results`: result shaping, errors and image content.

Behaviour lives in the services; see ``docs/guides/mcp.md``. This ``__init__`` imports nothing.
"""
