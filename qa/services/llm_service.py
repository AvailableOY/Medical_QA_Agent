import os
import requests
from dotenv import load_dotenv
import json
from qa.prompts.medical_prompt import MEDICAL_SYSTEM_PROMPT, build_rag_user_prompt


load_dotenv()


class LLMService:
    def __init__(self):
        self.api_key = os.getenv("LLM_API_KEY")
        self.api_url = os.getenv("LLM_API_URL")
        self.model_name = os.getenv("LLM_MODEL")

    def check_config(self):
        if not self.api_key:
            return False, "大模型 API Key 未配置，请检查 .env 文件中的 LLM_API_KEY。"

        if not self.api_url:
            return False, "大模型 API 地址未配置，请检查 .env 文件中的 LLM_API_URL。"

        if not self.model_name:
            return False, "大模型名称未配置，请检查 .env 文件中的 LLM_MODEL。"

        return True, "配置正常"

    def generate_answer(self, question: str, context: str = "", extra_instruction: str = "",use_rag_prompt: bool = True,) -> str:
        ok, msg = self.check_config()
        if not ok:
            return msg

        if use_rag_prompt:
            if context:
                user_content = build_rag_user_prompt(
                    question=question,
                    context=context,
                    extra_instruction=extra_instruction
                )
            else:
                user_content = build_rag_user_prompt(
                    question=question,
                    context="当前知识库未检索到相关资料。",
                    extra_instruction=extra_instruction
                )
        else:
            user_content = f"""
        请回答下面的用户问题。

        用户问题：
        {question}

        额外要求：
        {extra_instruction}

        回答要求：
        1. 如果是一般健康、饮食、运动、作息等科普问题，可以基于通用医学和健康常识回答；
        2. 不要声称答案来自知识库或参考资料；
        3. 不要编造具体文献、指南或数据来源；
        4. 涉及诊断、用药、疾病治疗、急症时，要提醒咨询专业医生；
        5. 回答要通俗、谨慎、有条理。
        """

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }

        payload = {
            "model": self.model_name,
            "messages": [
                {
                    "role": "system",
                    "content": MEDICAL_SYSTEM_PROMPT
                },
                {
                    "role": "user",
                    "content": user_content
                }
            ],
            "temperature": 0.3,
            "max_tokens": 1024
        }

        try:
            response = requests.post(
                self.api_url,
                headers=headers,
                json=payload,
                timeout=60
            )

            if response.status_code != 200:
                return f"大模型接口请求失败：{response.status_code}，{response.text}"

            result = response.json()

            return result["choices"][0]["message"]["content"]

        except requests.exceptions.ConnectionError:
            return "大模型服务连接失败，请检查 API 地址或网络连接。"

        except requests.exceptions.Timeout:
            return "大模型响应超时，请稍后重试。"

        except KeyError:
            return f"大模型返回格式异常：{response.text}"

        except Exception as e:
            return f"大模型调用失败：{str(e)}"
        

    def rewrite_question_with_history(self, question: str, history: list) -> str:
        """
        根据当前会话历史，将用户追问改写成完整问题。
        作用：避免“那可以吃吗”“这个怎么办”这种追问丢失上下文。
        """
        if not history:
            return question

        history_text_parts = []

        # Redis 里最新消息在前面，这里反转成正常对话顺序
        for item in reversed(history[-5:]):
            history_text_parts.append(
                f"用户：{item.get('question', '')}\n助手：{item.get('answer', '')}"
            )

        history_text = "\n\n".join(history_text_parts)

        prompt = f"""
    你是医疗问答系统中的问题改写助手。

    你的任务：
    根据历史对话，把用户当前问题改写成一个完整、独立、可检索的问题。

    要求：
    1. 只输出改写后的问题；
    2. 不要回答问题；
    3. 不要添加历史中没有的信息；
    4. 如果当前问题本身已经完整，就原样返回；
    5. 如果当前问题包含“那、这个、它、可以吃吗、怎么办”等指代词，要结合历史补全主语。

    历史对话：
    {history_text}

    当前问题：
    {question}

    改写后的完整问题：
    """.strip()

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

        payload = {
            "model": self.model_name,
            "messages": [
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
            "temperature": 0,
            "max_tokens": 128,
        }

        try:
            response = requests.post(
                self.api_url,
                headers=headers,
                json=payload,
                timeout=30,
            )

            if response.status_code != 200:
                return question

            result = response.json()
            rewritten_question = result["choices"][0]["message"]["content"].strip()

            return rewritten_question or question

        except Exception:
            return question
    def route_tools(self, question: str) -> dict:
        ok, msg = self.check_config()
        if not ok:
            return {
                "route": "vector_only",
                "vector_query": question,
                "graph_query": "",
                "entities": [],
                "limit": 5,
                "reason": msg,
            }

        system_prompt = """
    你是医疗问答系统的查询分析器，不负责回答用户问题。

    你的任务：
    1. 判断问题应该走哪条检索路线；
    2. 如果需要检索，拆分出适合不同知识源的查询词。

    可选 route：
    - vector_only：只需要医学文档检索，例如疾病、症状、检查、治疗、诊断、慢病管理等问题
    - graph_only：只需要知识图谱检索，例如中药、药材、食材、功效、禁忌、成分、适用人群等问题
    - both：同时需要医学文档和知识图谱，例如“糖尿病患者能不能吃苦瓜”“高血压患者能不能吃柚子”
    - general_answer：普通健康科普、生活方式、饮食运动、作息等问题，不需要查知识库也可以回答
    - no_tool：明显不属于医疗健康范围，或无法回答

    查询词生成规则：
    - vector_query：适合医学文档检索，优先提取疾病、症状、检查、治疗主题，例如“糖尿病”“高血压”“失眠”
    - graph_query：适合知识图谱检索，优先提取中药、药材、食材、植物实体，例如“苦瓜”“金银花”“薄荷”
    - 如果 route 是 vector_only，可以让 graph_query 为空字符串
    - 如果 route 是 graph_only，可以让 vector_query 为空字符串
    - 如果 route 是 both，必须同时给出 vector_query 和 graph_query
    - 不要把完整问题原句直接作为 graph_query，graph_query 应尽量是实体名

    只能返回 JSON，不要输出任何其他文字。

    JSON 格式：
    {
    "route": "vector_only | graph_only | both | general_answer | no_tool",
    "vector_query": "医学文档检索词",
    "graph_query": "知识图谱实体词",
    "entities": ["识别出的关键实体"],
    "limit": 5,
    "reason": "简短判断原因"
    }
    """

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }

        payload = {
            "model": self.model_name,
            "messages": [
                {
                    "role": "system",
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": question
                }
            ],
            "temperature": 0,
            "max_tokens": 256
        }

        try:
            response = requests.post(
                self.api_url,
                headers=headers,
                json=payload,
                timeout=30
            )

            if response.status_code != 200:
                return {
                    "route": "vector_only",
                    "vector_query": question,
                    "graph_query": "",
                    "entities": [],
                    "limit": 5,
                    "reason": f"模型路由请求失败：{response.status_code}",
                }

            result = response.json()
            content = result["choices"][0]["message"]["content"].strip()
            parsed = json.loads(content)

        except Exception as exc:
            return {
                "route": "vector_only",
                "vector_query": question,
                "graph_query": "",
                "entities": [],
                "limit": 5,
                "reason": f"模型路由失败：{str(exc)}",
            }

        allowed_routes = {
            "vector_only",
            "graph_only",
            "both",
            "general_answer",
            "no_tool",
        }

        route = parsed.get("route", "vector_only")
        if route not in allowed_routes:
            route = "vector_only"

        vector_query = parsed.get("vector_query") or ""
        graph_query = parsed.get("graph_query") or ""

        if route == "vector_only" and not vector_query:
            vector_query = question

        if route == "graph_only" and not graph_query:
            graph_query = question

        if route == "both":
            if not vector_query:
                vector_query = question
            if not graph_query:
                graph_query = question

        entities = parsed.get("entities", [])
        if not isinstance(entities, list):
            entities = []

        try:
            limit = int(parsed.get("limit", 5))
        except Exception:
            limit = 5

        limit = max(1, min(limit, 10))

        return {
            "route": route,
            "vector_query": vector_query,
            "graph_query": graph_query,
            "entities": entities,
            "limit": limit,
            "reason": parsed.get("reason", ""),
        }