import os
import json
import uuid
import chromadb
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
load_dotenv()
from qa.rag.document_loader import load_all_medical_docs
from qa.rag.text_splitter import RecursiveChineseTextSplitter
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

PARENT_DOCS_PATH = os.path.join(BASE_DIR, "data", "parent_docs", "parents.json")
CHROMA_CHILD_DIR = os.path.join(BASE_DIR, "data", "chroma_child_db")

COLLECTION_NAME = "medical_child_chunks"
EMBEDDING_MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL_PATH",
    r"D:\PythonModel\huggingface\bge-base-zh-v1.5"
)


def split_child_chunks(text: str, chunk_size: int = 450, overlap: int = 80):
    splitter = RecursiveChineseTextSplitter(
        chunk_size=chunk_size,
        overlap=overlap
    )
    return splitter.split_text(text)


def save_parent_docs(parent_docs):
    os.makedirs(os.path.dirname(PARENT_DOCS_PATH), exist_ok=True)

    parent_dict = {
        doc["parent_id"]: doc
        for doc in parent_docs
    }

    with open(PARENT_DOCS_PATH, "w", encoding="utf-8") as f:
        json.dump(parent_dict, f, ensure_ascii=False, indent=2)

    print(f"父文档保存完成：{PARENT_DOCS_PATH}")


def build_parent_child_index():
    print("开始加载 txt 医疗文档...")

    parent_docs = load_all_medical_docs()

    if not parent_docs:
        print("没有读取到文档，请检查 data/raw_docs")
        return

    print(f"共读取到 {len(parent_docs)} 个父文档。")

    save_parent_docs(parent_docs)

    print("开始加载 Embedding 模型...")
    embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    print("初始化 Chroma 子索引库...")
    client = chromadb.PersistentClient(path=CHROMA_CHILD_DIR)

    try:
        client.delete_collection(COLLECTION_NAME)
        print("已删除旧的 Chroma collection。")
    except Exception:
        pass

    collection = client.get_or_create_collection(name=COLLECTION_NAME)

    ids = []
    documents = []
    embeddings = []
    metadatas = []

    for parent_doc in parent_docs:
        parent_id = parent_doc["parent_id"]
        metadata = parent_doc["metadata"]
        sections = parent_doc.get("sections", {})

        # 只对正文部分做 child chunk 切分
        # 注意事项和安全提示不参与切片，后面 build_context 单独拼接
        content_for_child = sections.get("body") or parent_doc["content"]

        chunks = split_child_chunks(
            content_for_child,
            chunk_size=450,
            overlap=80
        )  

        for index, chunk in enumerate(chunks):
            child_id = str(uuid.uuid4())

            child_text_for_embedding = f"""
                标题：{metadata.get("title", "")}
                类别：{metadata.get("category", "")}
                关键词：{metadata.get("keywords", "")}
                内容：{chunk}
                """.strip()

            embedding = embedding_model.encode(child_text_for_embedding).tolist()

            ids.append(child_id)
            documents.append(chunk)
            embeddings.append(embedding)
            metadatas.append({
                "parent_id": parent_id,
                "child_id": child_id,
                "chunk_index": index,
                "title": metadata.get("title", ""),
                "category": metadata.get("category", ""),
                "system": metadata.get("system", ""),
                "source": metadata.get("source", ""),
                "keywords": metadata.get("keywords", ""),
                "filename": metadata.get("filename", "")
            })

    print(f"共生成 {len(documents)} 个子文档切片。")
    print("开始写入 Chroma...")

    if documents:
        collection.add(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas
        )

    print("父子索引构建完成。")
    print(f"父文档路径：{PARENT_DOCS_PATH}")
    print(f"子索引路径：{CHROMA_CHILD_DIR}")


if __name__ == "__main__":
    build_parent_child_index()