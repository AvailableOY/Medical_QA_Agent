import asyncio
import json
from typing import Any, Dict

from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client


class MedicalMCPClient:
    def __init__(self, url: str = "http://127.0.0.1:9000/mcp"):
        self.url = url

    async def call_tool_async(self, tool_name: str, arguments: Dict[str, Any]):
        async with streamablehttp_client(self.url) as (read, write, _):
            async with ClientSession(read, write) as session:
                await session.initialize()

                result = await session.call_tool(
                    tool_name,
                    arguments=arguments,
                )

                if not result.content:
                    return None

                content = result.content[0]

                if hasattr(content, "text"):
                    return json.loads(content.text)

                return content

    def call_tool(self, tool_name: str, arguments: Dict[str, Any]):
        return asyncio.run(
            asyncio.wait_for(
                self.call_tool_async(tool_name, arguments),
                timeout=120
            )
        )