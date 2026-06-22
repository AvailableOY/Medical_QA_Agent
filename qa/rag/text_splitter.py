import re
from typing import List


class RecursiveChineseTextSplitter:
    """
    面向中文医学文本的递归切分器。

    切分优先级：
    1. 段落：\n\n、\n
    2. 中文句末标点：。！？；
    3. 短句标点：，、：
    4. 英文标点：. ! ? ; ,
    5. 字符级硬切
    """

    def __init__(self, chunk_size: int = 450, overlap: int = 80):
        self.chunk_size = chunk_size
        self.overlap = overlap

        self.separators = [
            "\n\n",
            "\n",
            "。",
            "！",
            "？",
            "；",
            "，",
            "、",
            "：",
            ".",
            "!",
            "?",
            ";",
            ",",
            " "
        ]

    def split_text(self, text: str) -> List[str]:
        text = self._normalize_text(text)

        if not text:
            return []

        small_pieces = self._recursive_split(text, self.separators)

        chunks = self._merge_pieces(small_pieces)

        return chunks

    def _normalize_text(self, text: str) -> str:
        """
        基础清洗：
        1. 统一空白
        2. 去掉过多空行
        3. 保留必要换行用于段落切分
        """

        text = text.replace("\r\n", "\n").replace("\r", "\n")
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)

        return text.strip()

    def _recursive_split(self, text: str, separators: List[str]) -> List[str]:
        """
        递归切分文本。
        如果当前文本已经小于 chunk_size，直接返回。
        如果太长，依次尝试不同分隔符。
        """

        if len(text) <= self.chunk_size:
            return [text]

        if not separators:
            return self._hard_split(text)

        separator = separators[0]
        rest_separators = separators[1:]

        if separator not in text:
            return self._recursive_split(text, rest_separators)

        pieces = self._split_by_separator_keep_separator(text, separator)

        final_pieces = []

        for piece in pieces:
            piece = piece.strip()

            if not piece:
                continue

            if len(piece) <= self.chunk_size:
                final_pieces.append(piece)
            else:
                final_pieces.extend(
                    self._recursive_split(piece, rest_separators)
                )

        return final_pieces

    def _split_by_separator_keep_separator(self, text: str, separator: str) -> List[str]:
        """
        按分隔符切分，并尽量保留分隔符。
        比如按 '。' 切：
        ['白细胞升高常见于感染。', '也可能与炎症有关。']
        """

        if separator in ["\n\n", "\n", " "]:
            return text.split(separator)

        parts = text.split(separator)

        results = []

        for i, part in enumerate(parts):
            part = part.strip()

            if not part:
                continue

            if i < len(parts) - 1:
                results.append(part + separator)
            else:
                results.append(part)

        return results

    def _hard_split(self, text: str) -> List[str]:
        """
        最后的兜底硬切。
        """

        chunks = []
        start = 0

        while start < len(text):
            end = start + self.chunk_size
            chunk = text[start:end].strip()

            if chunk:
                chunks.append(chunk)

            start = end - self.overlap

            if start < 0:
                start = 0

            if start >= len(text):
                break

        return chunks

    def _merge_pieces(self, pieces: List[str]) -> List[str]:
        """
        把递归切出来的小片段合并成接近 chunk_size 的 chunk。
        同时保留 overlap。
        """

        chunks = []
        current_chunk = ""

        for piece in pieces:
            piece = piece.strip()

            if not piece:
                continue

            if not current_chunk:
                current_chunk = piece
                continue

            if len(current_chunk) + len(piece) <= self.chunk_size:
                current_chunk += piece
            else:
                chunks.append(current_chunk.strip())

                overlap_text = self._get_overlap_text(current_chunk)
                current_chunk = overlap_text + piece

        if current_chunk:
            chunks.append(current_chunk.strip())

        return chunks

    def _get_overlap_text(self, text: str) -> str:
        """
        获取 overlap 文本。
        尽量从句子边界开始，而不是直接截断。
        """

        if self.overlap <= 0:
            return ""

        if len(text) <= self.overlap:
            return text

        overlap_text = text[-self.overlap:]

        # 尽量从最近的标点后开始
        for sep in ["。", "！", "？", "；", "，"]:
            index = overlap_text.find(sep)
            if index != -1 and index + 1 < len(overlap_text):
                return overlap_text[index + 1:]

        return overlap_text