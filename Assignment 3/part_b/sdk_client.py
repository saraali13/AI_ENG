"""
Part B (steps 8-10) - the same conversation through the official MCP SDK.

  SERVER  src/server/main.py   (MCPServer, 3 tools)      -> a child process
  CLIENT  this file            (ClientSession over stdio)

The SDK hides the JSON. To show it anyway, the two message streams between the
session and the transport are wrapped in a "tap" that prints every JSON-RPC
message passing through. So you see both levels at once:

    session.call_tool("search", {...})      <- what you write
    {"jsonrpc":"2.0","id":3,"method":...}   <- what the SDK puts on the wire

Run:  PYTHONPATH=src python part_b/sdk_client.py
"""

import asyncio
import json
import os
import subprocess
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

SERVER = StdioServerParameters(command=sys.executable, args=["-m", "server.main"], env=dict(os.environ))
CUT = 300


def short(obj) -> str:
    text = json.dumps(obj, ensure_ascii=False)
    return text if len(text) <= CUT else f"{text[:CUT]} ... [cut: {len(text)} chars]"


class TappedWrite:
    """Wraps the stream the session WRITES to (client -> server)."""
    def __init__(self, inner):
        self._inner = inner

    async def send(self, item):
        print(f"      CLIENT -> SERVER  {short(item.message.model_dump(by_alias=True, exclude_none=True))}")
        await self._inner.send(item)

    def __getattr__(self, name):
        return getattr(self._inner, name)

    async def __aenter__(self):
        await self._inner.__aenter__()
        return self

    async def __aexit__(self, *exc):
        return await self._inner.__aexit__(*exc)


class TappedRead:
    """Wraps the stream the session READS from (server -> client)."""
    def __init__(self, inner):
        self._inner = inner

    def __aiter__(self):
        return self

    async def __anext__(self):
        item = await self._inner.__anext__()
        if not isinstance(item, Exception):
            print(f"      SERVER -> CLIENT  {short(item.message.model_dump(by_alias=True, exclude_none=True))}")
        return item

    async def receive(self):
        return await self._inner.receive()

    def __getattr__(self, name):
        return getattr(self._inner, name)

    async def __aenter__(self):
        await self._inner.__aenter__()
        return self

    async def __aexit__(self, *exc):
        return await self._inner.__aexit__(*exc)


async def main() -> None:
    print("=" * 78)
    print("MCP SDK client  ->  server: src/server/main.py")
    print("=" * 78)

    async with stdio_client(SERVER, errlog=subprocess.DEVNULL) as (read, write):
        async with ClientSession(TappedRead(read), TappedWrite(write)) as session:

            print("\n[1] await session.initialize()      (initialize + notifications/initialized)")
            info = await session.initialize()
            print(f"    -> server name = {info.server_info.name}, protocol = {info.protocol_version}")

            print("\n[2] await session.list_tools()      (tools/list)")
            tools = (await session.list_tools()).tools
            print(f"    -> the server exposes {len(tools)} tools:")
            for t in tools:
                print(f"       - {t.name}({', '.join(t.input_schema['properties'])})")

            print('\n[3] await session.call_tool("search", {"query": "can I bring a dog", "top_k": 1})')
            result = await session.call_tool("search", {"query": "can I bring a dog", "top_k": 1})
            print(f"    -> is_error={result.is_error}, {len(result.content)} content block(s) of type "
                  f"{result.content[0].type!r}")
            print("    -> text returned to the caller:")
            for line in result.content[0].text.splitlines()[:5]:
                print(f"       | {line}")

            print('\n[4] await session.call_tool("list_documents", {})   (a second tool)')
            result = await session.call_tool("list_documents", {})
            print(f"    -> {result.content[0].text.splitlines()}")

            print('\n[5] a wrong call: get_document("secret.txt")')
            result = await session.call_tool("get_document", {"name": "secret.txt"})
            print(f"    -> is_error={result.is_error}: {result.content[0].text[:110]}")

    print("\nConnection closed by leaving the two `async with` blocks; the server process stopped.")


if __name__ == "__main__":
    asyncio.run(main())
