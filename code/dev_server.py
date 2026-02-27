"""
Local dev server launcher that fixes sys.path ordering.

The code directory contains ~80 vendored packages that shadow system installs.
Many of these (pydantic_core, rpds, etc.) have missing C extensions locally.
This launcher ensures system site-packages are searched first.

Usage:  python3 dev_server.py [--port 8080]
"""
import sys
import os
import argparse

# === Fix sys.path: system packages FIRST, code dir LAST ===
code_dir = os.path.dirname(os.path.abspath(__file__))
# Remove code_dir and CWD entries, then re-add at the end
paths_to_move = {code_dir, os.getcwd(), ".", ""}
new_path = [p for p in sys.path if p not in paths_to_move]
new_path.append(code_dir)
sys.path[:] = new_path

import uvicorn  # noqa: E402 — now resolves to the system install


def main():
    parser = argparse.ArgumentParser(description="WAFR AgentCore local dev server")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--host", default="0.0.0.0")
    args = parser.parse_args()

    print(f"Starting WAFR dev server on {args.host}:{args.port}")
    print(f"  Entrypoint: agentcore_entrypoint:app")
    print(f"  Code dir:   {code_dir}")
    print(f"  Test with:  curl -X POST http://localhost:{args.port}/invocations -H 'Content-Type: application/json' -d '{{\"action\": \"list_sessions\"}}'")
    print()

    uvicorn.run(
        "agentcore_entrypoint:app",
        host=args.host,
        port=args.port,
        reload=True,
        reload_dirs=[code_dir],
    )


if __name__ == "__main__":
    main()
