"""End-to-end: start the real MCP server as a child process and call it over stdio."""
import os
import subprocess
import sys

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from server.embeddings import GLOVE_PATH

pytestmark = pytest.mark.skipif(
    os.environ.get("EMBED_BACKEND", "e5") == "glove" and not GLOVE_PATH.exists(),
    reason="GloVe file missing; run scripts/fetch_glove.py")


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    e = dict(os.environ, RAG_CHROMA_PATH=str(tmp_path_factory.mktemp("chroma")))
    e["PYTHONPATH"] = os.pathsep.join(sys.path)
    subprocess.run([sys.executable, "-m", "server.indexer"], env=e, check=True, capture_output=True)
    return e


async def _session(env):
    params = StdioServerParameters(command=sys.executable, args=["-m", "server.main"], env=env)
    return stdio_client(params, errlog=subprocess.DEVNULL)


async def test_tools_listed_and_search_works(env):
    async with stdio_client(StdioServerParameters(command=sys.executable, args=["-m", "server.main"], env=env),
                            errlog=subprocess.DEVNULL) as (r, w):
        async with ClientSession(r, w) as s:
            await s.initialize()
            names = {t.name for t in (await s.list_tools()).tools}
            assert names == {"search", "list_documents", "get_document"}

            hit = await s.call_tool("search", {"query": "can I bring a dog", "top_k": 3})
            assert not hit.is_error and "source:" in hit.content[0].text and "distance:" in hit.content[0].text

            only_faq = await s.call_tool("search", {"query": "tea", "top_k": 5, "source": "faq.txt"})
            assert all(line.split("|")[0].endswith("faq.txt ") for line in only_faq.content[0].text.splitlines()
                       if line.startswith("[") and "source:" in line)


async def test_bad_calls_are_errors_with_a_readable_reason(env):
    async with stdio_client(StdioServerParameters(command=sys.executable, args=["-m", "server.main"], env=env),
                            errlog=subprocess.DEVNULL) as (r, w):
        async with ClientSession(r, w) as s:
            await s.initialize()
            for name, args, expect in [
                ("search", {"query": "x", "top_k": 99}, "top_k must be between"),
                ("search", {"query": "x", "source": "nope.txt"}, "unknown source"),
                ("get_document", {"name": "../../etc/passwd"}, "no document named"),
                ("nonexistent", {}, "Unknown tool"),
            ]:
                res = await s.call_tool(name, args)
                assert res.is_error and expect in res.content[0].text, (name, res.content[0].text)
            ok = await s.call_tool("get_document", {"name": "faq.txt"})
            assert not ok.is_error and "ANIMALS" in ok.content[0].text
