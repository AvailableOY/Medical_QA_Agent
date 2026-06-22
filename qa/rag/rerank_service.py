import os
from dotenv import load_dotenv


load_dotenv()


class RerankService:
    def __init__(self):
        self.model_path = os.getenv("RERANKER_MODEL_PATH")
        self.reranker = None

        if self.model_path and os.path.exists(self.model_path):
            try:
                from sentence_transformers import CrossEncoder

                print("正在加载 Reranker 模型...")
                print(f"Reranker 路径：{self.model_path}")

                self.reranker = CrossEncoder(self.model_path)

                print("Reranker 模型加载完成。")

            except Exception as e:
                print(f"Reranker 加载失败，将使用规则重排序。错误：{e}")
                self.reranker = None
        else:
            print("未找到 Reranker 模型路径，将使用规则重排序。")

    def rerank(self, query: str, search_results: list, top_k: int = 3):
        if not search_results:
            return []

        if self.reranker is not None:
            return self._model_rerank(query, search_results, top_k)

        return self._rule_rerank(query, search_results, top_k)

    def _model_rerank(self, query: str, search_results: list, top_k: int):
        pairs = []

        for item in search_results:
            candidate_text = self._build_candidate_text(item)
            pairs.append([query, candidate_text])

        scores = self.reranker.predict(pairs)

        reranked_results = []

        for item, score in zip(search_results, scores):
            item["rerank_score"] = float(score)
            reranked_results.append(item)

        reranked_results = sorted(
            reranked_results,
            key=lambda x: x.get("rerank_score", 0),
            reverse=True
        )

        return reranked_results[:top_k]

    def _rule_rerank(self, query: str, search_results: list, top_k: int):
        query = query.strip()

        for item in search_results:
            metadata = item.get("metadata", {})
            base_score = float(item.get("score", 0))

            title = metadata.get("title", "")
            category = metadata.get("category", "")
            keywords = metadata.get("keywords", "")
            suitable_questions = metadata.get("suitable_questions", "")

            rule_score = base_score

            if title and title in query:
                rule_score += 2.0

            for kw in self._split_keywords(keywords):
                if kw and kw in query:
                    rule_score += 0.6

            for q in self._split_keywords(suitable_questions):
                if q and q in query:
                    rule_score += 0.8

            if any(word in query for word in ["功效", "作用", "主治", "禁忌", "注意", "用法"]):
                if category in ["中药", "疾病", "检查指标"]:
                    rule_score += 0.5

            matched_children = item.get("matched_children", [])
            rule_score += min(len(matched_children), 3) * 0.2

            item["rerank_score"] = rule_score

        reranked_results = sorted(
            search_results,
            key=lambda x: x.get("rerank_score", 0),
            reverse=True
        )

        return reranked_results[:top_k]

    def _build_candidate_text(self, item: dict):
        metadata = item.get("metadata", {})
        sections = item.get("sections", {})
        matched_children = item.get("matched_children", [])

        child_text = "\n".join([
            child.get("content", "")
            for child in matched_children[:3]
        ])

        return f"""
标题：{metadata.get("title", "")}
类别：{metadata.get("category", "")}
系统：{metadata.get("system", "")}
关键词：{metadata.get("keywords", "")}
适用问题：{metadata.get("suitable_questions", "")}

命中内容：
{child_text}

注意事项：
{sections.get("notes", "")}

安全提示：
{sections.get("safety", "")}
""".strip()

    def _split_keywords(self, text: str):
        if not text:
            return []

        for sep in ["，", "、", ";", "；"]:
            text = text.replace(sep, ",")

        return [
            item.strip()
            for item in text.split(",")
            if item.strip()
        ]
    def rerank_children(self, query: str, search_results: list, top_k_child: int = 2):
        """
        对每个父文档内部的 child chunk 再做一次重排序。
        这样可以保证最终塞给大模型的片段更贴近用户问题。
        """

        if not search_results:
            return []

        for item in search_results:
            matched_children = item.get("matched_children", [])

            if not matched_children:
                continue

            if self.reranker is not None:
                pairs = [
                    [query, child.get("content", "")]
                    for child in matched_children
                ]

                scores = self.reranker.predict(pairs)

                for child, score in zip(matched_children, scores):
                    child["child_rerank_score"] = float(score)

                matched_children = sorted(
                    matched_children,
                    key=lambda x: x.get("child_rerank_score", 0),
                    reverse=True
                )

            else:
                # 如果 reranker 没加载成功，就按原来的 child score 排
                matched_children = sorted(
                    matched_children,
                    key=lambda x: x.get("score", 0),
                    reverse=True
                )

            item["matched_children"] = matched_children[:top_k_child]

        return search_results