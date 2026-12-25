"""CLI entrypoint for the VidStudio MCP server."""

from __future__ import annotations

import argparse
import os


def main() -> None:
    parser = argparse.ArgumentParser(description="VidStudio MCP server")
    parser.add_argument(
        "--transport",
        choices=["stdio", "streamable-http", "sse"],
        default="stdio",
        help="MCP transport mode (default: stdio)",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host for HTTP transports")
    parser.add_argument("--port", type=int, default=7861, help="Bind port for HTTP transports")
    parser.add_argument(
        "--api-url",
        default=os.environ.get("VIDSTUDIO_API_URL", "http://127.0.0.1:7860"),
        help="VidStudio FastAPI backend URL",
    )
    parser.add_argument(
        "--no-autostart",
        action="store_true",
        help="Do not auto-start the VidStudio backend if unreachable",
    )
    args = parser.parse_args()

    os.environ["VIDSTUDIO_API_URL"] = args.api_url
    if args.no_autostart:
        os.environ["VIDSTUDIO_MCP_AUTOSTART"] = "0"

    from backend.mcp_server.server import configure_client, mcp

    configure_client(base_url=args.api_url, autostart=not args.no_autostart)

    if args.transport == "stdio":
        mcp.run(transport="stdio")
    else:
        mcp.run(transport=args.transport, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
