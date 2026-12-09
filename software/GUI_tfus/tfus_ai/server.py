"""Ways to call the API: a Model Context Protocol server over stdio, and a command line.

    python -m tfus_ai serve                          MCP server (for Claude Code, Claude Desktop, any MCP client)
    python -m tfus_ai list                           the tools
    python -m tfus_ai call evaluate_shot '{"shot": {...}}'
"""

import json
import sys

from .api import TfusApi
from .guard import FiringForbidden
from .registry import tools as tool_table

PROTOCOL = "2024-11-05"
INSTRUCTIONS = (
    "tFUS console without its screen. Start with the overview tool. You can evaluate shots against the FDA limits, "
    "run the MBN planning, read the safety board and stop it. You cannot make the transducer emit: START, CONFIG, "
    "CLEAR and amplifier-on are refused by the guard, and there is no Start tool."
)


def call(api, table, name, arguments):
    """Run one tool and return (payload, is_error)."""
    if name not in table:
        return {"error": {"type": "UnknownTool", "message": f"no tool {name!r}; see tools/list"}}, True
    try:
        return table[name][0](**(arguments or {})), False
    except FiringForbidden as error:
        return {"error": {"type": "FiringForbidden", "message": str(error)}}, True
    except TypeError as error:
        return {"error": {"type": "BadArguments", "message": str(error)}}, True
    except Exception as error:  # every failure is reported to the caller, none stops the server
        return {"error": {"type": type(error).__name__, "message": str(error)}}, True


def serve(api=None, stdin=None, stdout=None):
    """MCP over stdio: one JSON-RPC message per line. Anything printed elsewhere goes to stderr."""
    api = api or TfusApi()
    table = tool_table(api)
    stdin, out = stdin or sys.stdin, stdout or sys.stdout
    if stdout is None:
        sys.stdout = sys.stderr   # libraries that print must not corrupt the protocol stream

    def send(message):
        out.write(json.dumps(message) + "\n")
        out.flush()

    try:
        for line in stdin:
            if not line.strip():
                continue
            try:
                message = json.loads(line)
            except ValueError:
                send({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}})
                continue
            method, ident, params = message.get("method"), message.get("id"), message.get("params") or {}
            if method == "initialize":
                send({"jsonrpc": "2.0", "id": ident, "result": {
                    "protocolVersion": params.get("protocolVersion", PROTOCOL), "capabilities": {"tools": {}},
                    "serverInfo": {"name": "tfus-ai", "version": "1.0"}, "instructions": INSTRUCTIONS}})
            elif method == "ping":
                send({"jsonrpc": "2.0", "id": ident, "result": {}})
            elif method == "tools/list":
                send({"jsonrpc": "2.0", "id": ident, "result": {"tools": [spec for _f, spec in table.values()]}})
            elif method == "tools/call":
                payload, failed = call(api, table, params.get("name"), params.get("arguments"))
                text = json.dumps(payload, indent=2, ensure_ascii=False)
                send({"jsonrpc": "2.0", "id": ident, "result": {"content": [{"type": "text", "text": text}], "isError": failed}})
            elif ident is not None:
                send({"jsonrpc": "2.0", "id": ident, "error": {"code": -32601, "message": f"unknown method {method}"}})
    finally:
        api.close()


def main(argv=None):
    """Command line entry point."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    if argv[0] == "serve":
        serve()
        return 0
    api = TfusApi()
    table = tool_table(api)
    try:
        if argv[0] == "list":
            for name, (_f, spec) in table.items():
                print(f"{name}: {spec['description']}")
            return 0
        if argv[0] == "call" and len(argv) >= 2:
            payload, failed = call(api, table, argv[1], json.loads(argv[2]) if len(argv) > 2 else {})
            print(json.dumps(payload, indent=2, ensure_ascii=False))
            return 1 if failed else 0
        print(__doc__)
        return 2
    finally:
        api.close()
