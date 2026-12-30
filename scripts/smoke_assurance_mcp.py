"""End-to-end smoke test for the optional official MCP stdio integration."""
import os
import sys

import anyio
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def smoke():
    server = StdioServerParameters(command=sys.executable,
                                   args=["-m", "ksentinel.assurance.mcp_server"],
                                   env={"PYTHONPATH": os.environ.get("PYTHONPATH", "")})
    async with stdio_client(server) as (read, write):
        async with ClientSession(read, write) as client:
            await client.initialize()
            tools = (await client.list_tools()).tools
            assert len(tools) == 1
            tool = tools[0]
            assert tool.annotations.readOnlyHint and not tool.inputSchema["additionalProperties"]
            result = await client.call_tool(tool.name, {
                "task": "explain_audit", "sequence": "FLAIR", "acceleration": 4,
                "audit": {"flagged": False, "alpha": .05, "p_value": .16129, "calibration": "matched"},
            })
            assert not result.isError and result.structuredContent["route"] == "research_review", result
            denied = await client.call_tool(tool.name, {"task": "diagnose"})
            assert denied.structuredContent["route"] == "out_of_scope", denied
            print("MCP tool discovery, structured FLAIR review and scope refusal verified.")


if __name__ == "__main__":
    anyio.run(smoke)
