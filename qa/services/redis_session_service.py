import json
import os
import time
from typing import List, Dict, Any
import hashlib
import redis
from dotenv import load_dotenv

load_dotenv()

REDIS_URL = os.getenv("REDIS_URL", "redis://127.0.0.1:6379/0")

redis_client = redis.Redis.from_url(
    REDIS_URL,
    decode_responses=True,
)


def check_rate_limit(user_key: str, limit: int = 20, window_seconds: int = 60) -> bool:
    """
    固定窗口限流。
    同一个 user_id 或 IP 在 window_seconds 内最多请求 limit 次。
    """
    key = f"medical:rate:{user_key}"

    current = redis_client.incr(key)

    if current == 1:
        redis_client.expire(key, window_seconds)

    return current <= limit


def acquire_session_lock(session_id: str, expire_seconds: int = 120) -> bool:
    """
    会话级分布式锁。
    保证同一个 session_id 同一时间只有一个请求进入 Agent 流程。
    """
    key = f"medical:lock:session:{session_id}"

    return bool(
        redis_client.set(
            key,
            "1",
            nx=True,
            ex=expire_seconds,
        )
    )


def release_session_lock(session_id: str):
    """
    释放会话锁。
    """
    key = f"medical:lock:session:{session_id}"
    redis_client.delete(key)


def get_session_history(session_id: str, limit: int = 5) -> List[Dict[str, Any]]:
    """
    读取当前会话最近几轮对话。
    每个 session_id 使用独立 Redis key，避免不同用户上下文污染。
    """
    key = f"medical:session:{session_id}:messages"

    raw_items = redis_client.lrange(key, 0, limit - 1)

    history = []

    for item in raw_items:
        try:
            history.append(json.loads(item))
        except json.JSONDecodeError:
            continue

    return history


def append_session_history(
    session_id: str,
    question: str,
    answer: str,
    max_rounds: int = 5,
    ttl_seconds: int = 7200,
):
    """
    保存当前问答到 Redis 会话历史。
    只保留最近 max_rounds 轮，并设置 TTL，避免长期保存用户隐私数据。
    """
    key = f"medical:session:{session_id}:messages"

    message = {
        "question": question,
        "answer": answer,
        "created_at": int(time.time()),
    }

    redis_client.lpush(key, json.dumps(message, ensure_ascii=False))
    redis_client.ltrim(key, 0, max_rounds - 1)
    redis_client.expire(key, ttl_seconds)


def normalize_question(question: str) -> str:
    """
    对问题做简单规范化，避免因为空格、标点差异导致缓存 key 不一致。
    """
    return question.strip().replace(" ", "")


def build_question_hash(question: str) -> str:
    """
    使用 md5 生成问题 hash，避免 Redis key 过长。
    """
    normalized_question = normalize_question(question)
    return hashlib.md5(normalized_question.encode("utf-8")).hexdigest()


def is_cacheable_question(question: str, history: list = None) -> bool:
    """
    判断当前问题是否适合使用公共缓存。

    不缓存的情况：
    1. 有历史上下文，说明可能是追问；
    2. 问题中包含明显指代词，如“那、这个、刚才、我这种情况”；
    3. 问题过短，语义不完整。
    """
    history = history or []

    if history:
        return False

    question = question.strip()

    if len(question) < 5:
        return False

    context_words = [
        "那",
        "这个",
        "这种",
        "刚才",
        "上面",
        "前面",
        "它",
        "我这种情况",
        "我这样",
        "还能",
    ]

    if any(word in question for word in context_words):
        return False

    return True


def get_cached_answer(question: str):
    """
    查询公共热点问答缓存。
    只适用于不依赖用户上下文的通用医疗科普问题。
    """
    question_hash = build_question_hash(question)
    key = f"medical:qa:public:{question_hash}"

    cached_data = redis_client.get(key)

    if not cached_data:
        return None

    try:
        return json.loads(cached_data)
    except json.JSONDecodeError:
        return None


def set_cached_answer(question: str, data: dict, ttl_seconds: int = 1800):
    """
    写入公共热点问答缓存。
    默认缓存 30 分钟，避免答案长期不更新。
    """
    question_hash = build_question_hash(question)
    key = f"medical:qa:public:{question_hash}"

    redis_client.set(
        key,
        json.dumps(data, ensure_ascii=False),
        ex=ttl_seconds,
    )

def normalize_hot_question(question: str) -> str:
    """
    对热门问题做简单规范化。
    避免因为前后空格导致同一个问题被统计成多条。
    """
    return question.strip()


def record_hot_question(question: str):
    """
    使用 Redis SortedSet 统计热门问题。
    score 表示问题被提问的次数。
    """
    normalized_question = normalize_hot_question(question)

    if not normalized_question:
        return

    key = "medical:hot_questions"

    redis_client.zincrby(
        key,
        1,
        normalized_question,
    )


def get_hot_questions(limit: int = 10):
    """
    获取热门问题排行榜。
    按提问次数从高到低返回。
    """
    key = "medical:hot_questions"

    items = redis_client.zrevrange(
        key,
        0,
        limit - 1,
        withscores=True,
    )

    return [
        {
            "question": question,
            "count": int(score),
        }
        for question, score in items
    ]