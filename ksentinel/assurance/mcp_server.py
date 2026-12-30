"""Read-only MCP tool on stdio. Install the optional mcp extra to run it."""
from .policy import TOOL, interpret


def main():
    try:
        import anyio
        from mcp import types
        from mcp.server import Server
        from mcp.server.stdio import stdio_server
    except ImportError as exc:
        raise SystemExit('Install k-sentinel[mcp] on Python 3.11 or later.') from exc

    server = Server("k-sentinel-assurance")

    @server.list_tools()
    async def tools():
        return [types.Tool(name=TOOL["name"], description=TOOL["description"],
                           inputSchema=TOOL["parameters"], annotations=types.ToolAnnotations(
                               readOnlyHint=True, idempotentHint=True, openWorldHint=False,
                               destructiveHint=False))]

    @server.call_tool()
    async def call_tool(name, arguments):
        if name != TOOL["name"]:
            raise ValueError("unknown tool")
        return interpret(arguments)

    async def run():
        async with stdio_server() as (read, write):
            await server.run(read, write, server.create_initialization_options())

    anyio.run(run)


if __name__ == "__main__":
    main()
