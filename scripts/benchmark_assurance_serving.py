"""Measure local audit serving through a real MCP stdio round trip."""
import argparse
from collections import Counter
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter_ns

import anyio
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from ksentinel.assurance.independent import route_pair
from ksentinel.assurance.simulation import _percentile, historical_rows, request


async def benchmark(records):
    server = StdioServerParameters(command=sys.executable, args=["-m", "ksentinel.assurance.mcp_server"],
                                   env={"PYTHONPATH": os.environ.get("PYTHONPATH", "")})
    rows = historical_rows(records)
    # Deterministic stride through the cohort, rather than choosing convenient examples.
    sample = [rows[index * len(rows) // 240] for index in range(240)]
    latencies = []
    counts = Counter()
    async with stdio_client(server) as (read, write):
        async with ClientSession(read, write) as client:
            await client.initialize()
            tool, = (await client.list_tools()).tools
            for row in sample:
                payload = request(row) | {"sampling_pattern": row["pattern"]}
                _, expected = route_pair(row)
                start = perf_counter_ns()
                response = await client.call_tool(tool.name, payload)
                latencies.append((perf_counter_ns() - start) / 1e6)
                result = response.structuredContent or {}
                counts["valid"] += not response.isError and result == expected
                counts["provider_attempts"] += result.get("telemetry", {}).get("attempts", 0)
                counts[result.get("route", "missing")] += 1
    p95 = round(_percentile(latencies, .95), 3)
    return {"mode": "sequential warm MCP stdio calls, full round trip, excluding process startup",
            "requests": len(sample), "python": platform.python_version(), "system": platform.system(),
            "mcp_sdk": version("mcp"), "valid_responses": counts["valid"], "provider_attempts": counts["provider_attempts"],
            "p50_ms": round(_percentile(latencies, .5), 3), "p95_ms": p95,
            "max_ms": round(max(latencies), 3), "passes_p95_1500_ms": p95 <= 1500,
            "routes": {key: counts[key] for key in ("audit_only", "research_review", "abstain")}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--records", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    report = anyio.run(benchmark, args.records)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return int(report["valid_responses"] != report["requests"] or not report["passes_p95_1500_ms"]
               or report["provider_attempts"] != 0)


if __name__ == "__main__":
    raise SystemExit(main())
