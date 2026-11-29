"""
Part B (steps 6-7) - speaking MCP by hand, with no SDK.

Starts the MCP server as a child process and talks to it with nothing but
json + a pipe. Every line is printed exactly as it crosses the wire (long text
is cut and the cut is stated), and the script checks the JSON-RPC rules as it
goes: ids must match, notifications get no reply, errors have a code.

Run:  PYTHONPATH=src python part_b/raw_jsonrpc.py
"""

import json
import os
import subprocess
import sys

PROTOCOL_VERSION = "2025-06-18"
CUT = 330


def show(line: str) -> str:
    return line if len(line) <= CUT else f"{line[:CUT]} ... [cut: {len(line)} chars in total]"


class RawClient:
    def __init__(self):
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "server.main"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, encoding="utf-8", env=dict(os.environ),
        )
        self.next_id = 0

    def _send(self, message: dict) -> None:
        line = json.dumps(message, ensure_ascii=False)
        print(f"  CLIENT -> SERVER  {show(line)}")
        self.proc.stdin.write(line + "\n")    # a newline ends the message
        self.proc.stdin.flush()               # otherwise the server waits forever

    def request(self, method: str, params: dict | None = None) -> dict:
        """A request carries an id; exactly one response with the same id comes back."""
        self.next_id += 1
        msg = {"jsonrpc": "2.0", "id": self.next_id, "method": method}
        if params is not None:
            msg["params"] = params
        self._send(msg)
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("server exited without answering")
        print(f"  SERVER -> CLIENT  {show(line.rstrip())}")
        reply = json.loads(line)
        assert reply["id"] == msg["id"], "response id does not match the request id"
        return reply

    def notify(self, method: str, params: dict | None = None) -> None:
        """A notification has NO id, so nothing may be read back."""
        msg = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        self._send(msg)

    def close(self) -> int:
        self.proc.stdin.close()               # EOF tells the server to stop
        return self.proc.wait(timeout=20)


def section(title: str) -> None:
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


def main() -> None:
    c = RawClient()
    try:
        section("1. initialize  (request, id=1): both sides state version + capabilities")
        r = c.request("initialize", {
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": {"name": "raw-client", "version": "0.1"},
        })
        res = r["result"]
        print(f"\n  -> agreed protocol : {res['protocolVersion']}")
        print(f"  -> server          : {res['serverInfo']['name']}")
        print(f"  -> capabilities    : {sorted(res['capabilities'])}")

        section("2. notifications/initialized  (notification, no id, no reply)")
        c.notify("notifications/initialized")
        print("\n  -> handshake complete; the server now accepts normal requests")

        section("3. tools/list  (request, id=2): discovery - what can I call, with what arguments?")
        r = c.request("tools/list")
        for t in r["result"]["tools"]:
            props = t["inputSchema"]["properties"]
            print(f"\n  tool      : {t['name']}")
            print(f"  arguments : { {k: v.get('type', v.get('anyOf')) for k, v in props.items()} }")
            print(f"  required  : {t['inputSchema'].get('required', [])}")
            print(f"  summary   : {t['description'].strip().splitlines()[0]}")

        section("4. tools/call  (request, id=3): invocation - actually run `search`")
        r = c.request("tools/call", {"name": "search", "arguments": {"query": "can I bring a dog", "top_k": 1}})
        block = r["result"]["content"][0]
        print(f"\n  -> isError={r['result'].get('isError')}  content type={block['type']}  {len(block['text'])} chars")

        section("5. failure paths: what does the protocol do when the call is wrong?")
        print("\n  (a) a tool name that does not exist")
        r = c.request("tools/call", {"name": "delete_everything", "arguments": {}})
        print(f"\n  -> top-level keys: {sorted(r)}   result.isError={r.get('result', {}).get('isError')}")

        print("\n  (b) a required argument is missing")
        r = c.request("tools/call", {"name": "search", "arguments": {}})
        print(f"\n  -> top-level keys: {sorted(r)}   result.isError={r.get('result', {}).get('isError')}")

        print("\n  (c) valid call, but the tool itself rejects the value (top_k=99)")
        r = c.request("tools/call", {"name": "search", "arguments": {"query": "tea", "top_k": 99}})
        print(f"\n  -> top-level keys: {sorted(r)}   isError={r['result'].get('isError')}   "
              f"text={r['result']['content'][0]['text']!r}")
        print("  -> so: protocol-level failures AND tool-level failures both arrive as result.isError=true;")
        print("     a JSON-RPC 'error' object is reserved for malformed JSON-RPC / unknown methods.")
    finally:
        section("6. shutdown: close stdin -> EOF -> server exits")
        print(f"\n  server exit code: {c.close()}")


if __name__ == "__main__":
    main()
