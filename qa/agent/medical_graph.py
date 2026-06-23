from typing import TypedDict, List, Dict, Any

from langgraph.graph import StateGraph, END
from qa.services.answer_safety_service import answer_safety_check
from qa.services.llm_service import LLMService
from qa.rag.fallback_service import FallbackService
from qa.mcp.client import MedicalMCPClient
from qa.mcp.tools import (
    build_medical_doc_context,
    build_medical_doc_references,
    build_medical_graph_context,
    build_medical_graph_references,
)


llm_service = LLMService()
fallback_service = FallbackService()
mcp_client = MedicalMCPClient()

class MedicalQAState(TypedDict, total=False):
    question: str
    route: str
    search_results: List[Dict[str, Any]]
    graph_results: List[Dict[str, Any]]
    vector_context: str
    graph_context: str
    context: str
    references: List[Dict[str, Any]]
    fallback_result: Dict[str, Any]
    extra_instruction: str
    answer: str
    debug: Dict[str, Any]
    vector_query: str
    graph_query: str
    entities: List[str]
    user_id: str
    session_id: str
    request_id: str
    history: List[Dict[str, Any]]
    safety_check: Dict[str, Any]


    def _first_matched_keyword(question: str, keywords: List[str]) -> str:
        for word in keywords:
            if word in question:
                return word
        return ""


def _first_matched_keyword(question: str, keywords: List[str]) -> str:
    for word in keywords:
        if word in question:
            return word
    return ""

def rewrite_question(state: MedicalQAState) -> MedicalQAState:
    """
    多轮对话问题改写节点。
    在路由判断前执行，把“那可以吃西瓜吗？”改写成
    “糖尿病患者可以吃西瓜吗？”这种完整问题。
    """
    question = state["question"]
    history = state.get("history", [])

    if not history:
        return {
            **state,
            "original_question": question,
            "rewritten_question": question,
        }

    rewritten_question = llm_service.rewrite_question_with_history(
        question=question,
        history=history,
    )

    return {
        **state,
        "original_question": question,
        "question": rewritten_question,
        "rewritten_question": rewritten_question,
        "debug": {
            **state.get("debug", {}),
            "history_used": True,
            "original_question": question,
            "rewritten_question": rewritten_question,
            "history_count": len(history),
        }
    }

def classify_route(state: MedicalQAState) -> MedicalQAState:
    question = state["question"]

    graph_keywords = [
        "苦瓜", "黄瓜", "薄荷", "薄荷叶", "金银花", "甘草",
        "枇杷", "杨梅", "山茱萸", "冬虫夏草", "柚", "西瓜",
        "胡萝卜", "秋葵", "番石榴", "紫苏", "车前草"
    ]

    vector_keywords = [
        "糖尿病", "高血压", "贫血", "发热", "咳嗽", "头晕",
        "失眠", "感染", "疼痛", "拉肚子", "过敏", "感冒",
        "湿气重", "乏力", "耳痒", "荨麻疹","血糖"
    ]

    has_graph_entity = any(word in question for word in graph_keywords)
    has_vector_entity = any(word in question for word in vector_keywords)

    if has_graph_entity and has_vector_entity:
        route = "both"
    elif has_graph_entity:
        route = "graph_only"
    elif has_vector_entity:
        route = "vector_only"
    else:
        route = "unknown"

    result = {
        **state,
        "route": route
    }

    if route == "both":
        vector_entity = _first_matched_keyword(question, vector_keywords)
        graph_entity = _first_matched_keyword(question, graph_keywords)

        result["vector_query"] = vector_entity or question
        result["graph_query"] = graph_entity or question
        result["entities"] = [
            entity for entity in [vector_entity, graph_entity]
            if entity
        ]

    return result

def route_after_classify(state: MedicalQAState) -> str:
    route = state.get("route", "vector_only")

    if route == "unknown":
        return "llm_route"

    if route == "graph_only":
        return "retrieve_graph"

    return "retrieve_vector"

def route_after_llm_route(state: MedicalQAState) -> str:
    route = state.get("route", "vector_only")

    if route == "graph_only":
        return "retrieve_graph"

    if route == "no_tool":
        return "check_fallback"
    
    if route == "general_answer":
        return "generate_general_answer"

    return "retrieve_vector"
def llm_route(state: MedicalQAState) -> MedicalQAState:
    question = state["question"]

    route_result = llm_service.route_tools(question)

    return {
    **state,
    "route": route_result.get("route", "vector_only"),
    "vector_query": route_result.get("vector_query") or question,
    "graph_query": route_result.get("graph_query") or question,
    "entities": route_result.get("entities", []),
    "graph_limit": route_result.get("limit", 5),
    "debug": {
        **state.get("debug", {}),
        "llm_route": route_result,
    }
}
def route_after_vector(state: MedicalQAState) -> str:
    route = state.get("route", "vector_only")

    if route == "both":
        return "retrieve_graph"

    return "check_fallback"

def retrieve_vector(state: MedicalQAState) -> MedicalQAState:
    question = state.get("vector_query") or state.get("tool_query") or state["question"]

    try:
        tool_result = mcp_client.call_tool(
            "search_medical_docs_tool",
            {
                "query": question
            }
        )
    except Exception as exc:
        return {
            **state,
            "search_results": [],
            "debug": {
                **state.get("debug", {}),
                "vector_error": str(exc),
            }
        }

    search_results = tool_result.get("results", []) if tool_result else []

    return {
        **state,
        "search_results": search_results
    }

def retrieve_graph(state: MedicalQAState) -> MedicalQAState:
    question = state.get("graph_query") or state.get("tool_query") or state["question"]

    try:
        tool_result = mcp_client.call_tool(
            "search_medical_graph_tool",
            {
                "query": question,
                "limit": state.get("graph_limit", 5)
            }
        )
    except Exception as exc:
        return {
            **state,
            "graph_results": [],
            "debug": {
                **state.get("debug", {}),
                "graph_error": str(exc),
            }
        }

    graph_results = tool_result.get("results", []) if tool_result else []

    if tool_result and tool_result.get("error"):
        print("Neo4j graph search failed:", tool_result["error"])

    return {
        **state,
        "graph_results": graph_results
    }

def build_retrieval_instruction(search_results: list, graph_results: list) -> str:
    has_vector = bool(search_results)
    has_graph = bool(graph_results)

    if has_vector and has_graph:
        return (
            "\n当前已同时命中医学文档和知识图谱。"
            "请融合两类资料回答：医学文档用于疾病/健康管理，"
            "知识图谱用于食材/药材属性和注意事项。"
            "不要笼统说知识库资料不足。"
        )

    if has_vector:
        return (
            "\n当前只命中医学文档，未命中知识图谱。"
            "请主要依据医学文档回答；若涉及食材/药材，请说明该部分资料不足。"
        )

    if has_graph:
        return (
            "\n当前只命中知识图谱，未命中医学文档。"
            "请基于图谱说明食材/药材信息；涉及疾病治疗或慢病管理时，说明医学文档资料不足。"
        )

    return (
        "\n当前医学文档和知识图谱均未命中。"
        "请说明知识库资料不足，只给出谨慎的通用健康建议。"
    )

def check_fallback(state: MedicalQAState) -> MedicalQAState:
    question = state["question"]
    search_results = state.get("search_results", [])
    graph_results = state.get("graph_results", [])

    fallback_result = fallback_service.check(
        question=question,
        search_results=search_results
    )

    if graph_results and fallback_result["risk_level"] == "low_relevance":
        fallback_result = {
            "allow_answer": True,
            "answer_type": "normal_rag_answer",
            "risk_level": "normal",
            "reason": "Neo4j 图谱检索命中"
        }

    extra_instruction = fallback_service.build_safety_instruction(
        fallback_result["answer_type"]
    )

    extra_instruction += build_retrieval_instruction(
    search_results=search_results,
    graph_results=graph_results,
    )
    return {
        **state,
        "fallback_result": fallback_result,
        "extra_instruction": extra_instruction
    }


def build_context_and_references(state: MedicalQAState) -> MedicalQAState:
    search_results = state.get("search_results", [])
    graph_results = state.get("graph_results", [])

    vector_context = build_medical_doc_context(
        search_results,
        max_child_per_parent=2
    )

    graph_context = build_medical_graph_context(graph_results)

    context = "\n\n".join([
        part for part in [
            vector_context,
            graph_context
        ]
        if part
    ])

    references = build_medical_doc_references(search_results)
    graph_references = build_medical_graph_references(graph_results)

    references = references + graph_references

    return {
        **state,
        "vector_context": vector_context,
        "graph_context": graph_context,
        "context": context,
        "references": references,
        "debug": {
            **state.get("debug", {}),
            "route": state.get("route"),
            "vector_query": state.get("vector_query"),
            "graph_query": state.get("graph_query"),
            "vector_result_count": len(search_results),
            "graph_result_count": len(graph_results),
            "reference_count": len(references),
            "vector_context_length": len(vector_context),
            "graph_context_length": len(graph_context),
            "context_length": len(context),
        }
    }

def generate_general_answer(state: MedicalQAState) -> MedicalQAState:
    answer = llm_service.generate_answer(
        question=state["question"],
        context="",
        extra_instruction="这是一个通用健康科普问题，请直接回答，不要说当前知识库资料不足。",
        use_rag_prompt=False,
    )

    return {
        **state,
        "answer": answer,
        "references": [],
        "fallback_result": {
            "risk_level": "general_answer",
            "reason": "模型判断该问题适合通用健康科普回答，无需检索知识库",
        },
        "debug": {
            **state.get("debug", {}),
            "answer_mode": "general_answer",
        }
    }


def generate_answer(state: MedicalQAState) -> MedicalQAState:
    answer = llm_service.generate_answer(
        question=state["question"],
        context=state.get("context", ""),
        extra_instruction=state.get("extra_instruction", "")
    )

    return {
        **state,
        "answer": answer
    }
    
def safety_check_answer(state: MedicalQAState) -> MedicalQAState:
    """
    生成后安全校验节点。
    对大模型回答进行轻量规则检查，避免诊断、用药、急症等风险回答失控。
    """
    safety_result = answer_safety_check(
        question=state.get("question", ""),
        answer=state.get("answer", ""),
        fallback_result=state.get("fallback_result", {}),
        references=state.get("references", []),
    )

    answer = state.get("answer", "")

    # 如果发现风险且有补充提醒，则追加到答案末尾
    if safety_result.get("extra_notice"):
        answer = f"{answer}\n\n安全提示：\n{safety_result['extra_notice']}"

    return {
        **state,
        "answer": answer,
        "safety_check": safety_result,
        "debug": {
            **state.get("debug", {}),
            "answer_safety_passed": safety_result.get("passed"),
            "answer_safety_flags": safety_result.get("risk_flags", []),
        }
    }

def build_medical_qa_graph():
    workflow = StateGraph(MedicalQAState)

    workflow.add_node("rewrite_question", rewrite_question)
    workflow.add_node("retrieve_vector", retrieve_vector)
    workflow.add_node("retrieve_graph", retrieve_graph)
    workflow.add_node("check_fallback", check_fallback)
    workflow.add_node("build_context_and_references", build_context_and_references)
    workflow.add_node("generate_answer", generate_answer)
    workflow.add_node("safety_check_answer", safety_check_answer)
    workflow.add_node("classify_route", classify_route)
    workflow.add_node("llm_route", llm_route)
    workflow.add_node("generate_general_answer", generate_general_answer)
    workflow.set_entry_point("rewrite_question")
    workflow.add_edge("rewrite_question", "classify_route")
    workflow.add_conditional_edges(
        "classify_route",
        route_after_classify,
        {
            "retrieve_vector": "retrieve_vector",
            "retrieve_graph": "retrieve_graph",
            "llm_route": "llm_route",
        }
    )
    workflow.add_conditional_edges(
        "llm_route",
        route_after_llm_route,
        {
            "retrieve_vector": "retrieve_vector",
            "retrieve_graph": "retrieve_graph",
            "check_fallback": "check_fallback",
            "generate_general_answer": "generate_general_answer",
        }
    )
    workflow.add_conditional_edges(
        "retrieve_vector",
        route_after_vector,
        {
            "retrieve_graph": "retrieve_graph",
            "check_fallback": "check_fallback"
        }
    )

    workflow.add_edge("retrieve_graph", "check_fallback")
    workflow.add_edge("check_fallback", "build_context_and_references")
    workflow.add_edge("build_context_and_references", "generate_answer")
    workflow.add_edge("generate_answer", "safety_check_answer")
    workflow.add_edge("safety_check_answer", END)
    workflow.add_edge("generate_general_answer", "safety_check_answer")

    return workflow.compile()


medical_qa_graph = build_medical_qa_graph()
