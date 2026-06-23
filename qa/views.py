import json
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
import traceback
import time
from qa.models import ChatRecord
from qa.agent.medical_graph import medical_qa_graph, llm_service
from django.db.models import Avg, Count
import uuid

from qa.services.redis_session_service import (
    check_rate_limit,
    acquire_session_lock,
    release_session_lock,
    get_session_history,
    append_session_history,
    is_cacheable_question,
    get_cached_answer,
    set_cached_answer,
    record_hot_question,
    get_hot_questions,
)

def health(request):
    return JsonResponse({
        "code": 200,
        "msg": "Medical_QA_Agent 后端运行正常"
    })


def llm_check(request):
    ok, msg = llm_service.check_config()

    return JsonResponse({
        "code": 200 if ok else 500,
        "msg": msg
    })
@csrf_exempt
def chat(request):
    user_id = "anonymous"
    session_id = ""
    request_id = ""
    start_time = time.perf_counter()
    question = ""

    if request.method != "POST":
        return JsonResponse({
            "code": 405,
            "msg": "只支持 POST 请求"
        })

    try:
        body = request.body.decode("utf-8")

        if not body:
            return JsonResponse({
                "code": 400,
                "msg": "请求体不能为空"
            })

        data = json.loads(body)
        question = data.get("question", "").strip()
        # 记录热门问题，用于分析用户高频关注内容
        record_hot_question(question)
        user_id = data.get("user_id") or "anonymous"
        session_id = data.get("session_id") or str(uuid.uuid4())
        request_id = data.get("request_id") or str(uuid.uuid4())

        client_ip = request.META.get("REMOTE_ADDR", "unknown")
        rate_key = user_id if user_id != "anonymous" else client_ip

        if not check_rate_limit(rate_key):
            return JsonResponse({
                "code": 429,
                "msg": "请求过于频繁，请稍后再试",
                "data": {
                    "user_id": user_id,
                    "session_id": session_id,
                    "request_id": request_id,
                }
            })

        if not question:
            return JsonResponse({
                "code": 400,
                "msg": "问题不能为空"
            })
        
        # 记录热门问题，用 Redis SortedSet 统计问题出现次数
        record_hot_question(question)

        if not acquire_session_lock(session_id):
            return JsonResponse({
                "code": 429,
                "msg": "当前会话正在处理中，请稍后再试",
                "data": {
                    "user_id": user_id,
                    "session_id": session_id,
                    "request_id": request_id,
                }
            })


        print("[chat] received question:", question, flush=True)
        try:
            history = get_session_history(session_id)
            # 只有不依赖上下文的完整问题才走公共缓存，避免不同用户上下文污染
            cacheable = is_cacheable_question(question, history)
            cached_answer = get_cached_answer(question) if cacheable else None

            if cached_answer:
                result = cached_answer
                result["debug"] = {
                    **result.get("debug", {}),
                    "cache_hit": True,
                    "cache_type": "redis_public_answer",
                }
            else:
                result = medical_qa_graph.invoke({
                    "user_id": user_id,
                    "session_id": session_id,
                    "request_id": request_id,
                    "question": question,
                    "history": history,
                })

                result["debug"] = {
                    **result.get("debug", {}),
                    "cache_hit": False,
                    "cacheable": cacheable,
                }
        finally:
            release_session_lock(session_id)

        duration_ms = int((time.perf_counter() - start_time) * 1000)


        debug = result.get("debug") or {}
        fallback_result = result.get("fallback_result") or {}

        vector_query = result.get("vector_query") or debug.get("vector_query") or ""
        graph_query = result.get("graph_query") or debug.get("graph_query") or ""

        route = result.get("route") or ""
        answer = result.get("answer") or ""
        
        vector_result_count = debug.get("vector_result_count") or 0
        graph_result_count = debug.get("graph_result_count") or 0
        reference_count = debug.get("reference_count") or 0

        fallback_risk_level = fallback_result.get("risk_level") or ""
        fallback_reason = fallback_result.get("reason") or ""
        
        chat_record = ChatRecord.objects.create(
            question=question,
            answer=answer,
            route=route,
            vector_query=vector_query,
            graph_query=graph_query,
            vector_result_count=vector_result_count,
            graph_result_count=graph_result_count,
            reference_count=reference_count,
            fallback_risk_level=fallback_risk_level,
            fallback_reason=fallback_reason,
            duration_ms=duration_ms,
            user_id=user_id,
            session_id=session_id,
            request_id=request_id,
        )
        append_session_history(
            session_id=session_id,
            question=question,
            answer=answer,
        )
        # 只有正常生成且适合缓存的问题才写入公共缓存
        if result.get("debug", {}).get("cacheable") and not result.get("debug", {}).get("cache_hit"):
            set_cached_answer(
                question=question,
                data={
                    "route": result.get("route", ""),
                    "answer": result.get("answer", ""),
                    "references": result.get("references", []),
                    "fallback_result": result.get("fallback_result", {}),
                    "debug": {
                        **result.get("debug", {}),
                        "from_cache_source": "agent_result",
                    },
                    "vector_query": result.get("vector_query", ""),
                    "graph_query": result.get("graph_query", ""),
                },
                ttl_seconds=1800,
            )
        print("[chat] graph finished", flush=True)


        return JsonResponse({
            "code": 200,
            "msg": "success",
            "data": {
                "chat_record_id": chat_record.id,
                "user_id": user_id,
                "session_id": session_id,
                "request_id": request_id,
                "question": question,
                "route": result.get("route"),
                "answer": result.get("answer", ""),
                "references": result.get("references", []),
                "fallback": {
                    "risk_level": result.get("fallback_result", {}).get("risk_level"),
                    "reason": result.get("fallback_result", {}).get("reason")
                },
                "safety_check": result.get("safety_check", {}),
                "debug": result.get("debug", {})
            }
        })

    except json.JSONDecodeError:
        return JsonResponse({
            "code": 400,
            "msg": "JSON 格式错误"
        })

    except Exception as e:
        traceback.print_exc()
        duration_ms = int((time.perf_counter() - start_time) * 1000)
        chat_record = None
        if question:
            chat_record = ChatRecord.objects.create(
                user_id=user_id,
                session_id=session_id,
                request_id=request_id,
                question=question,
                route="error",
                duration_ms=duration_ms,
                error=str(e),
            )
        return JsonResponse({
            "code": 500,
            "msg": "系统异常",
            "error": str(e),
            "data": {
                "chat_record_id": chat_record.id if chat_record else None,
                "user_id": user_id,
                "session_id": session_id,
                "request_id": request_id,
            }
        })
def chat_records(request):
    if request.method != "GET":
        return JsonResponse({
            "code": 405,
            "msg": "只支持 GET 请求"
        })

    limit = request.GET.get("limit", 20)

    try:
        limit = int(limit)
    except ValueError:
        limit = 20

    limit = max(1, min(limit, 100))

    records = ChatRecord.objects.all()[:limit]

    data = []

    for record in records:
        data.append({
            "id": record.id,
            "user_id": record.user_id,
            "session_id": record.session_id,
            "request_id": record.request_id,
            "question": record.question,
            "answer": record.answer,
            "route": record.route,
            "vector_query": record.vector_query,
            "graph_query": record.graph_query,
            "vector_result_count": record.vector_result_count,
            "graph_result_count": record.graph_result_count,
            "reference_count": record.reference_count,
            "fallback_risk_level": record.fallback_risk_level,
            "fallback_reason": record.fallback_reason,
            "duration_ms": record.duration_ms,
            "error": record.error,
            "created_at": record.created_at.strftime("%Y-%m-%d %H:%M:%S"),
        })

    return JsonResponse({
        "code": 200,
        "msg": "success",
        "data": data
    })

def chat_record_stats(request):
    if request.method != "GET":
        return JsonResponse({
            "code": 405,
            "msg": "只支持 GET 请求"
        })

    total = ChatRecord.objects.count()

    if total == 0:
        return JsonResponse({
            "code": 200,
            "msg": "success",
            "data": {
                "total": 0,
                "avg_duration_ms": 0,
                "avg_vector_result_count": 0,
                "avg_graph_result_count": 0,
                "avg_reference_count": 0,
                "error_count": 0,
                "error_rate": 0,
                "route_stats": {},
                "fallback_stats": {}
            }
        })

    aggregate_data = ChatRecord.objects.aggregate(
        avg_duration_ms=Avg("duration_ms"),
        avg_vector_result_count=Avg("vector_result_count"),
        avg_graph_result_count=Avg("graph_result_count"),
        avg_reference_count=Avg("reference_count"),
    )

    route_rows = ChatRecord.objects.values("route").annotate(
        count=Count("id")
    ).order_by("-count")

    fallback_rows = ChatRecord.objects.values("fallback_risk_level").annotate(
        count=Count("id")
    ).order_by("-count")

    route_stats = {}

    for item in route_rows:
        route = item["route"] or "unknown"
        route_stats[route] = item["count"]

    fallback_stats = {}

    for item in fallback_rows:
        fallback = item["fallback_risk_level"] or "unknown"
        fallback_stats[fallback] = item["count"]

    error_count = ChatRecord.objects.exclude(error="").count()
    error_rate = round(error_count / total, 4)

    return JsonResponse({
        "code": 200,
        "msg": "success",
        "data": {
            "total": total,
            "avg_duration_ms": round(aggregate_data["avg_duration_ms"] or 0, 2),
            "avg_vector_result_count": round(aggregate_data["avg_vector_result_count"] or 0, 2),
            "avg_graph_result_count": round(aggregate_data["avg_graph_result_count"] or 0, 2),
            "avg_reference_count": round(aggregate_data["avg_reference_count"] or 0, 2),
            "error_count": error_count,
            "error_rate": error_rate,
            "route_stats": route_stats,
            "fallback_stats": fallback_stats,
        }
    })

def hot_questions(request):
    if request.method != "GET":
        return JsonResponse({
            "code": 405,
            "msg": "只支持 GET 请求"
        })

    limit = request.GET.get("limit", 10)

    try:
        limit = int(limit)
    except ValueError:
        limit = 10

    limit = max(1, min(limit, 50))

    data = get_hot_questions(limit=limit)

    return JsonResponse({
        "code": 200,
        "msg": "success",
        "data": data
    })