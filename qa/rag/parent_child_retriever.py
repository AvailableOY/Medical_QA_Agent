import os
import json
import chromadb
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer


load_dotenv()


BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

PARENT_DOCS_PATH = os.path.join(BASE_DIR, "data", "parent_docs", "parents.json")
CHROMA_CHILD_DIR = os.path.join(BASE_DIR, "data", "chroma_child_db")

COLLECTION_NAME = "medical_child_chunks"

EMBEDDING_MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL_PATH",
    r"D:\PythonModel\huggingface\bge-base-zh-v1.5"
)


class ParentChildRetriever:
    def __init__(self):
        """
        初始化父子检索器：
        1. 加载本地 embedding 模型
        2. 连接 Chroma 子索引库
        3. 加载父文档 parents.json
        """

        print("正在加载 Embedding 模型...")
        self.embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)

        print("正在连接 Chroma 子索引库...")
        self.client = chromadb.PersistentClient(path=CHROMA_CHILD_DIR)

        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME
        )

        print("正在加载父文档...")
        self.parent_docs = self._load_parent_docs()

        print("父子检索器初始化完成。")

    def _load_parent_docs(self):
        """
        加载父文档 JSON。
        parent_docs 的结构：
        {
            "parent_id": {
                "parent_id": "...",
                "content": "...",
                "metadata": {...},
                "sections": {...}
            }
        }
        """

        if not os.path.exists(PARENT_DOCS_PATH):
            raise FileNotFoundError(
                f"父文档文件不存在：{PARENT_DOCS_PATH}，请先运行 parent_child_builder.py 构建索引。"
            )

        with open(PARENT_DOCS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    def rewrite_query(self, query: str) -> str:
        """
        对泛问题做简单改写，提升召回核心介绍、功效、主治、注意事项的概率。
        """

        vague_words = ["怎么样", "是什么", "介绍一下", "讲讲", "说说"]

        if any(word in query for word in vague_words):
            return query + " 功效 主治 用法 注意事项 禁忌"

        return query
    def search(self, query: str, top_k_child: int = 5, top_k_parent: int = 3):
        """
        父子检索流程：
        1. 将用户问题向量化
        2. 在 Chroma 中检索最相似的 child chunks
        3. 根据 child metadata 中的 parent_id 找回父文档
        4. 对同一个 parent 的多个 child 命中分数进行累加
        5. 返回 top_k_parent 个父文档
        """

        if not query or not query.strip():
            return []

        query = query.strip()

        rewritten_query = self.rewrite_query(query)
        query_embedding = self.embedding_model.encode(rewritten_query).tolist()

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k_child
        )

        child_docs = results.get("documents", [[]])[0]
        child_metadatas = results.get("metadatas", [[]])[0]
        child_distances = results.get("distances", [[]])[0]
        child_ids = results.get("ids", [[]])[0]

        parent_scores = {}
        matched_children = {}

        for child_id, child_doc, metadata, distance in zip(
            child_ids,
            child_docs,
            child_metadatas,
            child_distances
        ):
            parent_id = metadata.get("parent_id")

            if not parent_id:
                continue

            # Chroma 的 distance 越小表示越相似
            # 这里转成相关性分数，越大越相关
            score = 1 / (1 + float(distance))

            if parent_id not in parent_scores:
                parent_scores[parent_id] = 0.0
                matched_children[parent_id] = []

            parent_scores[parent_id] += score

            matched_children[parent_id].append({
                "child_id": child_id,
                "content": child_doc,
                "distance": float(distance),
                "score": score,
                "metadata": metadata
            })

        sorted_parent_ids = sorted(
            parent_scores.keys(),
            key=lambda pid: parent_scores[pid],
            reverse=True
        )[:top_k_parent]

        final_results = []

        for parent_id in sorted_parent_ids:
            parent_doc = self.parent_docs.get(parent_id)

            if not parent_doc:
                continue

            final_results.append({
                "parent_id": parent_id,
                "parent_content": parent_doc.get("content", ""),
                "metadata": parent_doc.get("metadata", {}),
                "sections": parent_doc.get("sections", {}),
                "score": parent_scores[parent_id],
                "matched_children": matched_children[parent_id]
            })

        return final_results

    def build_references(self, search_results):
        """
        生成接口返回用的 references。
        """

        references = []

        for item in search_results:
            metadata = item.get("metadata", {})
            matched_children = item.get("matched_children", [])

            references.append({
                "title": metadata.get("title", ""),
                "category": metadata.get("category", ""),
                "system": metadata.get("system", ""),
                "source": metadata.get("source", ""),
                "filename": metadata.get("filename", ""),
                "score": item.get("score", 0),
                "rerank_score": item.get("rerank_score", None),
                "matched_children": [
                    {
                        "chunk_index": child["metadata"].get("chunk_index"),
                        "distance": child.get("distance"),
                        "score": child.get("score"),
                        "child_rerank_score": child.get("child_rerank_score"),
                        "content_preview": child.get("content", "")[:120]
                    }
                    for child in matched_children
                ]
            })

        return references
    def build_context(self, search_results, max_child_per_parent: int = 2):
        """
        构造给大模型的上下文。

        优化点：
        1. 不再直接拼接完整 parent_content，避免上下文过长；
        2. 只拼接命中的 child chunk；
        3. 附带父文档元数据、注意事项和安全提示；
        4. 每个父文档最多放 max_child_per_parent 个子切片。
        """

        if not search_results:
            return ""

        context_parts = []

        for index, item in enumerate(search_results, start=1):
            metadata = item.get("metadata", {})
            sections = item.get("sections", {})
            matched_children = item.get("matched_children", [])

            # 按 score 从高到低排序，只取前几个最相关 child
            matched_children = sorted(
                matched_children,
                key=lambda x: x.get("score", 0),
                reverse=True
            )[:max_child_per_parent]

            child_text = "\n\n".join([
                f"片段 {i + 1}：\n{child.get('content', '')}"
                for i, child in enumerate(matched_children)
            ])

            notes = sections.get("notes", "")
            safety = sections.get("safety", "")

            context_parts.append(
                f"""【参考资料 {index}】
    标题：{metadata.get("title", "")}
    类别：{metadata.get("category", "")}
    系统：{metadata.get("system", "")}
    来源：{metadata.get("source", "")}
    关键词：{metadata.get("keywords", "")}
    文件名：{metadata.get("filename", "")}

    【命中内容】
    {child_text}

    【注意事项】
    {notes}

    【安全提示】
    {safety}
    """
            )

        return "\n\n".join(context_parts)


if __name__ == "__main__":
    retriever = ParentChildRetriever()

    query = "西瓜怎么样"

    results = retriever.search(
        query=query,
        top_k_child=5,
        top_k_parent=3
    )

    print("\n检索问题：", query)
    print("\n检索到的父文档数量：", len(results))

    for i, item in enumerate(results, start=1):
        metadata = item["metadata"]

        print("\n" + "=" * 60)
        print(f"结果 {i}")
        print("标题：", metadata.get("title"))
        print("类别：", metadata.get("category"))
        print("来源：", metadata.get("source"))
        print("综合分数：", item.get("score"))
        print("父文档内容预览：")
        print(item.get("parent_content", "")[:300])

        print("\n命中的子切片：")
        for child in item.get("matched_children", []):
            print("-" * 40)
            print("chunk_index：", child["metadata"].get("chunk_index"))
            print("distance：", child.get("distance"))
            content = child.get("content", "")
            print("长度：", len(content))
            print("content：")
            print(content)