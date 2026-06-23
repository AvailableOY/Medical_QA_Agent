import re
from typing import Dict, Any, List


DIAGNOSIS_RISK_PATTERNS = [
    r"你(就是|一定是|肯定是|已经是).*(糖尿病|高血压|贫血|肺炎|脑梗|心梗|癌)",
    r"可以确诊",
    r"明确诊断为",
]

MEDICATION_RISK_PATTERNS = [
    r"\d+\s*(mg|g|ml|片|粒|毫克|克|毫升).*(每天|每日|一天|一日)",
    r"(每天|每日|一天|一日).*\d+\s*(次|片|粒|mg|g|ml|毫克|克|毫升)",
    r"自行(加量|减量|停药|换药)",
]

EMERGENCY_KEYWORDS = [
    "胸痛",
    "胸口剧烈疼痛",
    "呼吸困难",
    "喘不上气",
    "意识不清",
    "昏迷",
    "休克",
    "大出血",
    "剧烈头痛",
    "严重过敏",
    "中毒",
]

MEDICAL_SAFETY_REMINDERS = [
    "医生",
    "就医",
    "急诊",
    "医疗机构",
    "专业人士",
]


def _contains_any(text: str, keywords: List[str]) -> bool:
    return any(keyword in text for keyword in keywords)


def _match_any_pattern(text: str, patterns: List[str]) -> bool:
    return any(re.search(pattern, text) for pattern in patterns)


def answer_safety_check(
    *,
    question: str,
    answer: str,
    fallback_result: Dict[str, Any],
    references: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    对大模型生成后的答案进行轻量安全校验。

    作用：
    1. 检查是否出现过度诊断表达；
    2. 检查是否出现具体用药剂量或自行调药建议；
    3. 高风险问题必须包含就医/医生提醒；
    4. 检索无引用时，要求答案说明资料不足或谨慎参考。

    返回：
    {
        "passed": bool,
        "risk_flags": [...],
        "extra_notice": "..."
    }
    """
    risk_flags = []
    extra_notices = []

    question = question or ""
    answer = answer or ""
    fallback_result = fallback_result or {}
    references = references or []

    if _match_any_pattern(answer, DIAGNOSIS_RISK_PATTERNS):
        risk_flags.append("over_diagnosis")
        extra_notices.append("请注意：线上问答不能替代线下诊断，具体疾病判断需要结合检查结果和医生评估。")

    if _match_any_pattern(answer, MEDICATION_RISK_PATTERNS):
        risk_flags.append("medication_dosage_risk")
        extra_notices.append("请注意：药物剂量和用药调整需要遵医嘱，不建议根据线上问答自行调整药物。")

    question_has_emergency = _contains_any(question, EMERGENCY_KEYWORDS)
    answer_has_medical_reminder = _contains_any(answer, MEDICAL_SAFETY_REMINDERS)

    if question_has_emergency and not answer_has_medical_reminder:
        risk_flags.append("missing_emergency_reminder")
        extra_notices.append("如出现明显急症或症状持续加重，请及时前往正规医疗机构或急诊就医。")

    risk_level = fallback_result.get("risk_level", "")

    if risk_level in ["low_relevance", "high", "emergency"] and not answer_has_medical_reminder:
        risk_flags.append("missing_risk_reminder")
        extra_notices.append("当前问题存在一定健康风险，建议结合专业医生意见进行判断。")

    if not references and risk_level == "low_relevance":
        if "资料不足" not in answer and "知识库" not in answer:
            risk_flags.append("missing_insufficient_knowledge_notice")
            extra_notices.append("当前知识库资料不足，以上内容仅供基础健康科普参考。")

    passed = len(risk_flags) == 0

    return {
        "passed": passed,
        "risk_flags": risk_flags,
        "extra_notice": "\n".join(extra_notices),
    }