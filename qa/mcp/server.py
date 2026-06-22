from pathlib import Path
from mcp.server.fastmcp import FastMCP

from qa.mcp.tools import search_medical_docs, search_medical_graph


LOG_PATH = Path("mcp_debug.log")
'''
python -m qa.mcp.server
'''

def log(msg: str):
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(msg + "\n")


mcp = FastMCP("medical-qa-tools")


@mcp.tool(description="根据用户问题检索医学文档知识库，返回相关医学资料片段。")
def search_medical_docs_tool(query: str) -> dict:
    log(f"[docs] start: {query}")
    result = search_medical_docs(query=query)
    log(f"[docs] done: {result.get('result_count')}")
    return result


@mcp.tool(description="根据用户问题检索医学知识图谱，适合查询药材、食材、功效、禁忌等结构化关系。")
def search_medical_graph_tool(query: str, limit: int = 5) -> dict:
    log(f"[graph] start: {query}")
    result = search_medical_graph(query=query, limit=limit)
    log(f"[graph] done: {result.get('result_count')} error={result.get('error')}")
    return result

if __name__ == "__main__":
    log("[server] starting")
    mcp.settings.host = "127.0.0.1"
    mcp.settings.port = 9000
    mcp.run(transport="streamable-http")