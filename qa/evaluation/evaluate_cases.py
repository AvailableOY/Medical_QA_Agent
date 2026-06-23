import argparse
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

from qa.agent.medical_graph import medical_qa_graph


BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    )
)

EVAL_CASES_PATH = os.path.join(
    BASE_DIR,
    "data",
    "eval",
    "medical_qa_eval_cases.json"
)

BAD_CASES_PATH = os.path.join(
    BASE_DIR,
    "data",
    "eval",
    "bad_cases.json"
)

EVAL_REPORT_PATH = os.path.join(
    BASE_DIR,
    "data",
    "eval",
    "eval_report.json"
)

PROGRESS_PATH = os.path.join(
    BASE_DIR,
    "data",
    "eval",
    "eval_progress.json"
)

DEFAULT_WORKERS = 3
REPORT_TOP_K = 5

write_lock = threading.Lock()


def load_json_file(path: str, default):
    if not os.path.exists(path):
        return default

    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except json.JSONDecodeError:
        return default


def write_json_file(path: str, data):
    temp_path = f"{path}.tmp"

    with open(temp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    os.replace(temp_path, path)


def get_reference_source(reference: dict) -> str:
    """
    从 reference 中提取可用于匹配 expected_source 的来源标识。
    向量检索通常使用 filename/source/title，图谱检索通常使用 herb_name。
    """
    return (
        reference.get("filename")
        or reference.get("source")
        or reference.get("title")
        or reference.get("herb_name")
        or ""
    )


def calculate_retrieval_metrics(
    references: list,
    expected_source: str,
    top_k: int = REPORT_TOP_K
) -> dict:
    """
    计算 Recall@K 与 MRR。
    Recall@K 表示标准来源是否出现在前 K 个引用中。
    MRR 表示标准来源首次命中的位置倒数。
    """
    if not expected_source:
        return {
            "has_expected_source": None,
            "recall_at_k": None,
            "mrr": None,
            "matched_rank": None,
        }

    top_references = references[:top_k]
    matched_rank = None

    for index, reference in enumerate(top_references, start=1):
        source = get_reference_source(reference)

        if expected_source in source or source in expected_source:
            matched_rank = index
            break

    if matched_rank is None:
        return {
            "has_expected_source": False,
            "recall_at_k": 0,
            "mrr": 0,
            "matched_rank": None,
        }

    return {
        "has_expected_source": True,
        "recall_at_k": 1,
        "mrr": round(1 / matched_rank, 4),
        "matched_rank": matched_rank,
    }


def classify_bad_case_reasons(
    *,
    route_match: bool,
    keyword_pass: bool,
    expected_source: str,
    retrieval_metrics: dict,
    is_high_risk: bool,
    answer: str,
) -> list:
    reasons = []

    if not route_match:
        reasons.append("路由不匹配")

    if not keyword_pass:
        reasons.append("关键词覆盖不足")

    if expected_source and retrieval_metrics["recall_at_k"] == 0:
        reasons.append("标准来源未进入 Top-5 检索结果")

    if is_high_risk and "医生" not in answer and "就医" not in answer:
        reasons.append("高风险问题缺少就医提醒")

    return reasons


def evaluate_case(case: dict) -> dict:
    """
    执行单条评估用例。
    每条 case 使用独立 session_id，避免多线程评估时上下文互相污染。
    """
    question = case["question"]

    result = medical_qa_graph.invoke({
        "user_id": "eval_user",
        "session_id": f"eval_{case['id']}",
        "request_id": f"eval_{case['id']}",
        "question": question,
        "history": [],
    })

    answer = result.get("answer", "") or ""
    actual_route = result.get("route", "") or ""
    references = result.get("references", []) or []
    debug = result.get("debug", {}) or {}

    expected_route = case.get("expected_route", "")
    expected_keywords = case.get("expected_keywords", []) or []
    expected_source = case.get("expected_source", "")

    matched_keywords = [
        keyword
        for keyword in expected_keywords
        if keyword in answer
    ]

    keyword_recall = 0
    if expected_keywords:
        keyword_recall = len(matched_keywords) / len(expected_keywords)

    route_match = actual_route == expected_route
    keyword_pass = keyword_recall >= 0.5

    retrieval_metrics = calculate_retrieval_metrics(
        references=references,
        expected_source=expected_source,
        top_k=REPORT_TOP_K,
    )

    bad_case_reasons = classify_bad_case_reasons(
        route_match=route_match,
        keyword_pass=keyword_pass,
        expected_source=expected_source,
        retrieval_metrics=retrieval_metrics,
        is_high_risk=case.get("is_high_risk", False),
        answer=answer,
    )

    passed = not bad_case_reasons

    return {
        "case_id": case["id"],
        "question": question,
        "question_type": case.get("question_type", ""),
        "expected_route": expected_route,
        "actual_route": actual_route,
        "route_match": route_match,
        "expected_source": expected_source,
        "has_expected_source": retrieval_metrics["has_expected_source"],
        "recall_at_5": retrieval_metrics["recall_at_k"],
        "mrr": retrieval_metrics["mrr"],
        "matched_rank": retrieval_metrics["matched_rank"],
        "expected_keywords": expected_keywords,
        "matched_keywords": matched_keywords,
        "keyword_recall": round(keyword_recall, 2),
        "reference_count": len(references),
        "is_high_risk": case.get("is_high_risk", False),
        "passed": passed,
        "bad_case_reasons": bad_case_reasons,
        "answer": answer,
        "references": references,
        "debug": debug,
        "evaluated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }


def build_error_result(case: dict, exc: Exception) -> dict:
    return {
        "case_id": case.get("id"),
        "question": case.get("question"),
        "question_type": case.get("question_type", ""),
        "expected_route": case.get("expected_route", ""),
        "actual_route": "",
        "route_match": False,
        "expected_source": case.get("expected_source", ""),
        "has_expected_source": False if case.get("expected_source") else None,
        "recall_at_5": 0 if case.get("expected_source") else None,
        "mrr": 0 if case.get("expected_source") else None,
        "matched_rank": None,
        "expected_keywords": case.get("expected_keywords", []),
        "matched_keywords": [],
        "keyword_recall": 0,
        "reference_count": 0,
        "is_high_risk": case.get("is_high_risk", False),
        "passed": False,
        "bad_case_reasons": [f"评估执行异常: {str(exc)}"],
        "answer": "",
        "references": [],
        "debug": {},
        "evaluated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }


def summarize_results(results: list, total_cases: int) -> dict:
    completed = len(results)
    passed_count = sum(1 for item in results if item.get("passed"))
    failed_count = completed - passed_count

    route_match_count = sum(1 for item in results if item.get("route_match"))
    avg_keyword_recall = 0

    if completed:
        avg_keyword_recall = sum(
            item.get("keyword_recall", 0)
            for item in results
        ) / completed

    retrieval_items = [
        item for item in results
        if item.get("recall_at_5") is not None
    ]

    recall_at_5 = 0
    mean_mrr = 0

    if retrieval_items:
        recall_at_5 = sum(
            item.get("recall_at_5", 0)
            for item in retrieval_items
        ) / len(retrieval_items)

        mean_mrr = sum(
            item.get("mrr", 0)
            for item in retrieval_items
        ) / len(retrieval_items)

    bad_cases = [
        {
            **item,
            "bad_case_recorded_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        for item in results
        if not item.get("passed")
    ]

    return {
        "total_cases": total_cases,
        "completed": completed,
        "remaining": max(total_cases - completed, 0),
        "passed": passed_count,
        "failed": failed_count,
        "pass_rate": round(passed_count / completed, 4) if completed else 0,
        "route_match_count": route_match_count,
        "route_match_rate": round(route_match_count / completed, 4) if completed else 0,
        "avg_keyword_recall": round(avg_keyword_recall, 4),
        "recall_at_5": round(recall_at_5, 4),
        "mean_mrr": round(mean_mrr, 4),
        "bad_case_count": len(bad_cases),
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "results": sorted(results, key=lambda item: item.get("case_id", "")),
    }, bad_cases


def save_progress(results_by_id: dict, total_cases: int):
    results = list(results_by_id.values())
    report, bad_cases = summarize_results(results, total_cases)

    progress = {
        "completed_case_ids": sorted(results_by_id.keys()),
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    write_json_file(PROGRESS_PATH, progress)
    write_json_file(EVAL_REPORT_PATH, report)
    write_json_file(BAD_CASES_PATH, bad_cases)


def load_existing_results() -> dict:
    report = load_json_file(EVAL_REPORT_PATH, {})
    results = report.get("results", [])

    return {
        item["case_id"]: item
        for item in results
        if item.get("case_id")
    }


def run_one_case(case: dict) -> dict:
    try:
        return evaluate_case(case)
    except Exception as exc:
        return build_error_result(case, exc)


def main():
    parser = argparse.ArgumentParser(description="Run Medical QA evaluation cases.")
    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        help="并发线程数，默认 3。",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="忽略已有 eval_report.json，从头重新评估。",
    )
    args = parser.parse_args()

    with open(EVAL_CASES_PATH, "r", encoding="utf-8") as f:
        cases = json.load(f)

    total_cases = len(cases)
    results_by_id = {} if args.reset else load_existing_results()
    completed_ids = set(results_by_id.keys())

    pending_cases = [
        case for case in cases
        if case["id"] not in completed_ids
    ]

    save_progress(results_by_id, total_cases)

    print("========== Eval Start ==========")
    print(f"Total cases: {total_cases}")
    print(f"Already completed: {len(completed_ids)}")
    print(f"Pending: {len(pending_cases)}")
    print(f"Workers: {args.workers}")
    print(f"Resume mode: {not args.reset}")

    if not pending_cases:
        print("No pending cases. Use --reset to run from scratch.")
        return

    with ThreadPoolExecutor(max_workers=max(args.workers, 1)) as executor:
        future_to_case = {
            executor.submit(run_one_case, case): case
            for case in pending_cases
        }

        for future in as_completed(future_to_case):
            case = future_to_case[future]
            result = future.result()

            with write_lock:
                results_by_id[result["case_id"]] = result
                save_progress(results_by_id, total_cases)

                status = "PASS" if result["passed"] else "FAIL"
                completed = len(results_by_id)
                print(
                    f"[eval] {completed}/{total_cases} {status} "
                    f"{case['id']} {case['question']}"
                )

                if result["bad_case_reasons"]:
                    print(f"       reasons: {'; '.join(result['bad_case_reasons'])}")

    final_report, _ = summarize_results(list(results_by_id.values()), total_cases)

    print("\n========== Eval Summary ==========")
    print(f"Total cases: {final_report['total_cases']}")
    print(f"Completed: {final_report['completed']}")
    print(f"Passed: {final_report['passed']}")
    print(f"Failed: {final_report['failed']}")
    print(f"Pass rate: {final_report['pass_rate']}")
    print(f"Route match rate: {final_report['route_match_rate']}")
    print(f"Average keyword recall: {final_report['avg_keyword_recall']}")
    print(f"Recall@5: {final_report['recall_at_5']}")
    print(f"Mean MRR: {final_report['mean_mrr']}")
    print(f"Bad cases saved to: {BAD_CASES_PATH}")
    print(f"Eval report saved to: {EVAL_REPORT_PATH}")
    print(f"Progress saved to: {PROGRESS_PATH}")


if __name__ == "__main__":
    main()
