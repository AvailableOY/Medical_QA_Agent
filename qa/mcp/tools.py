from pathlib import Path

TOOLS_LOG_PATH = Path("mcp_tools_debug.log")


def tool_log(msg: str):
    with TOOLS_LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(msg + "\n")

from typing import Any, Dict
import sys
from contextlib import redirect_stdout

_retriever = None
_rerank_service = None
_graph_retriever = None


def _get_vector_services():
    global _retriever, _rerank_service

    if _retriever is None:
        from qa.rag.parent_child_retriever import ParentChildRetriever

        _retriever = ParentChildRetriever()

    if _rerank_service is None:
        from qa.rag.rerank_service import RerankService

        _rerank_service = RerankService()

    return _retriever, _rerank_service


def _get_graph_retriever():
    global _graph_retriever

    if _graph_retriever is None:
        from qa.graph.graph_retriever import GraphRetriever

        _graph_retriever = GraphRetriever()

    return _graph_retriever


def search_medical_docs(
    query: str,
    top_k_child: int = 15,
    top_k_parent: int = 8,
    top_k_rerank: int = 3,
    top_k_child_rerank: int = 2,
    min_rerank_score: float = 0.3,
) -> Dict[str, Any]:
    with redirect_stdout(sys.stderr):
        retriever, rerank_service = _get_vector_services()

        search_results = retriever.search(
            query=query,
            top_k_child=top_k_child,
            top_k_parent=top_k_parent,
        )

        search_results = rerank_service.rerank(
            query=query,
            search_results=search_results,
            top_k=top_k_rerank,
        )

        search_results = [
            item for item in search_results
            if item.get("rerank_score", 0) >= min_rerank_score
        ]

        search_results = rerank_service.rerank_children(
            query=query,
            search_results=search_results,
            top_k_child=top_k_child_rerank,
        )

    return {
        "source": "chroma",
        "query": query,
        "results": search_results,
        "result_count": len(search_results),
    }

def simplify_graph_results(graph_results: list) -> list:
    simplified = []

    for item in graph_results:
        facts = []

        for fact in item.get("facts", []):
            if not fact:
                continue

            props = fact.get("props", {}) or {}

            facts.append({
                "rel_type": str(fact.get("rel_type", "")),
                "labels": [
                    str(label)
                    for label in fact.get("labels", [])
                ],
                "name": str(props.get("name", "")),
                "description": str(props.get("description", "")),
                "items": props.get("items", []),
            })

        simplified.append({
            "herb_name": str(item.get("herb_name", "")),
            "description": str(item.get("description", "")),
            "facts": facts[:30],
        })

    return simplified
def search_medical_graph(query: str, limit: int = 5) -> Dict[str, Any]:
    try:
        tool_log(f"[tools] enter search_medical_graph query={query}")

        with redirect_stdout(sys.stderr):
            tool_log("[tools] before get graph retriever")
            graph_retriever = _get_graph_retriever()
            tool_log("[tools] after get graph retriever")

            tool_log("[tools] before graph search")
            graph_results = graph_retriever.search(
                query=query,
                limit=limit,
            )
            tool_log(f"[tools] after graph search count={len(graph_results)}")

        error = None

    except Exception as exc:
        tool_log(f"[tools] error: {repr(exc)}")
        graph_results = []
        error = str(exc)

    return {
        "source": "neo4j",
        "query": query,
        "results": simplify_graph_results(graph_results),
        "result_count": len(graph_results),
        "error": error,
    }


def build_medical_doc_context(search_results: list, max_child_per_parent: int = 2) -> str:
    if not search_results:
        return ""

    retriever, _ = _get_vector_services()

    return retriever.build_context(
        search_results,
        max_child_per_parent=max_child_per_parent,
    )


def build_medical_doc_references(search_results: list) -> list:
    if not search_results:
        return []

    retriever, _ = _get_vector_services()

    return retriever.build_references(search_results)


def build_medical_graph_context(graph_results: list) -> str:
    if not graph_results:
        return ""

    parts = []

    for index, item in enumerate(graph_results, start=1):
        facts_text = []

        for fact in item.get("facts", []):
            if not fact:
                continue

            rel_type = fact.get("rel_type", "")
            name = fact.get("name", "")

            if name:
                facts_text.append(f"- {rel_type}: {name}")

        parts.append(f"""
【图谱资料 {index}】
药材：{item.get("herb_name", "")}
简介：{item.get("description", "")}

结构化关系：
{chr(10).join(facts_text)}
""".strip())

    return "\n\n".join(parts)


def build_medical_graph_references(graph_results: list) -> list:
    return [
        {
            "type": "neo4j_graph",
            "herb_name": item.get("herb_name"),
            "fact_count": len(item.get("facts", [])),
        }
        for item in graph_results
    ]
