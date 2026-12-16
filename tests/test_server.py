import asyncio
import json

from graphrag_agent.config import Settings
from graphrag_agent.server import create_server

from .conftest import CORPUS


def _call(server, name, args):
    """Call a tool in-process and return its JSON payload (MCP v2 CallToolResult)."""
    result = asyncio.run(server.call_tool(name, args))
    assert not result.is_error, result.content
    return json.loads(result.content[0].text)


def test_tools_are_registered(tmp_path):
    server = create_server(Settings(None, None, "m", "e", str(tmp_path / "ix")))
    names = {t.name for t in asyncio.run(server.list_tools())}
    assert names == {"index_folder", "index_stats", "search", "explore_entity", "ask"}


def test_index_then_ask_over_mcp(tmp_path):
    server = create_server(Settings(None, None, "m", "e", str(tmp_path / "ix")))
    meta = _call(server, "index_folder", {"path": str(CORPUS)})
    assert meta["documents"] == 6
    ent = _call(server, "explore_entity", {"name": "Voltara Cells"})
    assert ent["found"] and ent["neighbours"]
    ans = _call(server, "ask", {"question": "Who approved Voltara Cells as a supplier?"})
    assert "Marcus Lindqvist" in ans["answer"] and ans["citations"]
