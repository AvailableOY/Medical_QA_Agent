import os
import uuid
from typing import Dict, List


BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW_DOCS_DIR = os.path.join(BASE_DIR, "data", "raw_docs")


def parse_medical_txt(file_path: str) -> Dict:
    """
    解析标准格式的医疗 txt 文档。

    标准格式：
    标题：
    类别：
    系统：
    来源：
    关键词：
    适用问题：

    正文：
    注意事项：
    安全提示：
    """

    filename = os.path.basename(file_path)

    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read().strip()

    metadata = {
        "title": "",
        "category": "",
        "system": "",
        "source": "",
        "keywords": "",
        "suitable_questions": "",
        "filename": filename,
    }

    field_map = {
        "标题：": "title",
        "类别：": "category",
        "系统：": "system",
        "来源：": "source",
        "关键词：": "keywords",
        "适用问题：": "suitable_questions",
    }

    content_sections = {
        "正文": [],
        "注意事项": [],
        "安全提示": [],
    }

    current_section = None

    lines = text.splitlines()

    for raw_line in lines:
        line = raw_line.strip()

        if not line:
            continue

        # 解析元数据字段
        matched_metadata = False
        for prefix, key in field_map.items():
            if line.startswith(prefix):
                metadata[key] = line.replace(prefix, "", 1).strip()
                matched_metadata = True
                break

        if matched_metadata:
            continue

        # 解析内容区块
        if line.startswith("正文："):
            current_section = "正文"
            rest = line.replace("正文：", "", 1).strip()
            if rest:
                content_sections[current_section].append(rest)
            continue

        if line.startswith("注意事项："):
            current_section = "注意事项"
            rest = line.replace("注意事项：", "", 1).strip()
            if rest:
                content_sections[current_section].append(rest)
            continue

        if line.startswith("安全提示："):
            current_section = "安全提示"
            rest = line.replace("安全提示：", "", 1).strip()
            if rest:
                content_sections[current_section].append(rest)
            continue

        # 普通正文行归入当前 section
        if current_section:
            content_sections[current_section].append(line)

    # 兜底：如果标题为空，用文件名作为标题
    if not metadata["title"]:
        metadata["title"] = os.path.splitext(filename)[0]

    if not metadata["keywords"]:
        metadata["keywords"] = metadata["title"]

    # 组合父文档内容
    body = "\n".join(content_sections["正文"]).strip()
    notes = "\n".join(content_sections["注意事项"]).strip()
    safety = "\n".join(content_sections["安全提示"]).strip()

    content_parts = []

    if body:
        content_parts.append(f"正文：\n{body}")

    if notes:
        content_parts.append(f"注意事项：\n{notes}")

    if safety:
        content_parts.append(f"安全提示：\n{safety}")

    content = "\n\n".join(content_parts).strip()

    if not content:
        raise ValueError(f"文档正文为空，请检查文件格式：{filename}")

    return {
        "parent_id": str(uuid.uuid4()),
        "content": content,
        "metadata": metadata,
        "sections": {
            "body": body,
            "notes": notes,
            "safety": safety
        }
    }


def load_all_medical_docs() -> List[Dict]:
    docs = []

    if not os.path.exists(RAW_DOCS_DIR):
        raise FileNotFoundError(f"目录不存在：{RAW_DOCS_DIR}")

    for filename in os.listdir(RAW_DOCS_DIR):
        if not filename.endswith(".txt"):
            continue

        file_path = os.path.join(RAW_DOCS_DIR, filename)

        try:
            doc = parse_medical_txt(file_path)
            docs.append(doc)
            print(f"读取成功：{filename}")

        except Exception as e:
            print(f"读取失败：{filename}，原因：{e}")

    return docs