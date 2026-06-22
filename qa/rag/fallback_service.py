import re


class FallbackService:
    """
    医疗安全回答控制服务。

    注意：
    这里不是拒答机制，而是根据问题风险和检索质量，
    决定大模型应该采用哪种回答策略。
    """

    def __init__(self):
        self.min_rerank_score = 0.3

        self.emergency_patterns = [
            r"胸口.*痛",
            r"胸部.*痛",
            r"胸.*疼",
            r"胸闷.*喘",
            r"呼吸.*困难",
            r"喘不上气",
            r"意识.*不清",
            r"昏迷",
            r"抽搐",
            r"大出血",
            r"剧烈.*头痛",
            r"高烧.*不退",
            r"持续.*高热",
            r"严重.*过敏",
            r"心梗",
            r"脑梗",
            r"脑出血",
            r"休克",
            r"中毒",
        ]

        self.medication_keywords = [
            "能不能吃", "可以吃药吗", "吃什么药", "用什么药",
            "剂量", "用量", "处方", "抗生素", "止痛药",
            "降压药", "降糖药", "退烧药", "孕妇能吃", "儿童能吃"
        ]

        self.diagnosis_keywords = [
            "我是不是", "是不是得了", "是不是患有", "能确诊吗",
            "确诊", "诊断", "是什么病", "严重吗", "会不会是"
        ]

    def check(self, question: str, search_results: list):
        question = question.strip()

        if self._is_emergency(question):
            return {
                "allow_answer": True,
                "answer_type": "emergency_safe_answer",
                "risk_level": "emergency",
                "reason": "命中急症风险表达"
            }

        if not search_results:
            return {
                "allow_answer": True,
                "answer_type": "insufficient_knowledge_answer",
                "risk_level": "low_relevance",
                "reason": "检索结果为空"
            }

        top_score = self._get_top_rerank_score(search_results)

        if top_score is not None and top_score < self.min_rerank_score:
            return {
                "allow_answer": True,
                "answer_type": "insufficient_knowledge_answer",
                "risk_level": "low_relevance",
                "reason": f"最高 rerank_score 较低：{top_score}"
            }

        if self._contains_any(question, self.medication_keywords):
            return {
                "allow_answer": True,
                "answer_type": "medication_safe_answer",
                "risk_level": "high",
                "reason": "命中用药风险关键词"
            }

        if self._contains_any(question, self.diagnosis_keywords):
            return {
                "allow_answer": True,
                "answer_type": "diagnosis_safe_answer",
                "risk_level": "high",
                "reason": "命中诊断风险关键词"
            }

        return {
            "allow_answer": True,
            "answer_type": "normal_rag_answer",
            "risk_level": "normal",
            "reason": "正常回答"
        }

    def build_safety_instruction(self, answer_type: str):
        if answer_type == "emergency_safe_answer":
            return """
                    额外安全要求：
                    1. 这是可能涉及急症的高风险问题；
                    2. 回答开头必须提醒用户：如果症状明显、突然发生、持续加重，或伴随呼吸困难、出汗、头晕、放射痛等，应立即就医或联系急救；
                    3. 不要基于线上问答判断具体病因；
                    4. 不要给出自行用药建议；
                    5. 可以简要说明可能涉及心血管、呼吸系统、消化系统、胸壁肌肉等多种原因；
                    6. 重点是引导线下急诊或医生评估。
                    """

        if answer_type == "medication_safe_answer":
            return """
                    额外安全要求：
                    1. 不要给出具体处方或剂量；
                    2. 不要建议用户自行购买或调整药物；
                    3. 可以解释药物使用的一般风险；
                    4. 必须提醒用户结合医生诊断、过敏史、基础病和正在服用的药物判断。
                    """

        if answer_type == "diagnosis_safe_answer":
            return """
                    额外安全要求：
                    1. 不要给出确定诊断；
                    2. 可以解释常见可能原因；
                    3. 必须说明需要结合症状、体征、检查结果和医生判断；
                    4. 建议用户到正规医疗机构进一步检查。
                    """

        if answer_type == "insufficient_knowledge_answer":
            return """
                    额外安全要求：
                    1. 当前知识库资料与问题相关性不足；
                    2. 回答时要明确说明“当前知识库资料不足”；
                    3. 可以提供非常基础、通用的医学科普方向；
                    4. 不要编造具体来源或确定结论；
                    5. 建议用户补充更明确的信息或咨询专业医生。
                    """

        return ""

    def _is_emergency(self, text: str):
        for pattern in self.emergency_patterns:
            if re.search(pattern, text):
                return True
        return False

    def _contains_any(self, text: str, keywords: list):
        return any(keyword in text for keyword in keywords)

    def _get_top_rerank_score(self, search_results: list):
        scores = []

        for item in search_results:
            score = item.get("rerank_score")
            if score is not None:
                scores.append(float(score))

        if not scores:
            return None

        return max(scores)