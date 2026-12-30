"""保留规范化正文和行号；结构决定父段，检索子段始终指向原文范围。"""

import hashlib
import re
from bisect import bisect_left, bisect_right
from threading import Event
from uuid import UUID, uuid5

from lingmeng.apiErrors import ApiError


textFileLimit = 5 * 1024 * 1024
documentFileLimit = 20 * 1024 * 1024
parsedTextLimit = 10 * 1024 * 1024
blockLimit = 10000
documentParsers = {"pdf": "pdfTextV1", "docx": "docxTextV1"}
processingConfig = {
    "parser": "textStructureV1", "chunker": "unicodeWindowsV1",
    "chunkCharacters": 1000, "parentCharacters": 3600, "overlapCharacters": 120,
    "analyzer": "jieba0421NfkcV1", "retrieval": "bm25s0316Lucene", "k1": 1.2, "b": 0.75,
}


def processingConfigFor(fileFormat: str) -> dict:
    parser = documentParsers.get(fileFormat)
    return {**processingConfig, "parser": parser} if parser else processingConfig


def decodeText(raw: bytes) -> str:
    if not raw or len(raw) > textFileLimit:
        raise ApiError(413, "knowledgeTooLarge", "资料不能为空且不能超过 5 MiB")
    encoding = "utf-16" if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
    try:
        content = raw.decode(encoding)
    except UnicodeError:
        raise ApiError(422, "invalidTextEncoding", "资料仅支持 UTF-8 或带 BOM 的 UTF-16") from None
    if any(ord(character) < 32 and character not in "\t\r\n" for character in content):
        raise ApiError(422, "invalidTextContent", "资料含有二进制或无效控制字符")
    content = content.replace("\r\n", "\n").replace("\r", "\n")
    if not content.strip():
        raise ApiError(422, "emptyKnowledge", "资料正文不能为空")
    if len(content.encode("utf-8")) > parsedTextLimit:
        raise ApiError(413, "knowledgeTooLarge", "规范化正文超过 10 MiB")
    return content


def parseBlocks(content: str, fileFormat: str) -> list[dict]:
    lines = content.splitlines(keepends=True)
    blocks = []
    headings: list[tuple[int, str]] = []
    offset = 0
    index = 0
    while index < len(lines):
        line = lines[index]
        stripped = line.strip()
        if not stripped:
            offset += len(line)
            index += 1
            continue
        start = offset
        firstLine = index + 1
        kind = "paragraph"
        heading = re.match(r"^ {0,3}(#{1,6})\s+(.+?)\s*#*\s*$", line) if fileFormat == "md" else None
        plainHeading = fileFormat == "txt" and len(stripped) <= 100 and re.match(
            r"^(第[一二三四五六七八九十百\d]+[幕场章节部分]|\d+[.、]\s+|【.+】|(?:PROP|RULE)-\d+)", stripped,
        )
        setext = fileFormat == "md" and index + 1 < len(lines) and re.fullmatch(r" {0,3}(?:=+|-+)\s*", lines[index + 1])
        if heading or plainHeading or setext:
            level = len(heading[1]) if heading else 2
            if plainHeading and stripped.startswith("第") or setext and lines[index + 1].strip().startswith("="):
                level = 1
            title = heading[2] if heading else stripped
            headings = [(depth, value) for depth, value in headings if depth < level] + [(level, title[:200])]
            kind = "heading"
            size = 2 if setext and not heading else 1
        elif fileFormat == "md" and re.match(r"^ {0,3}(`{3,}|~{3,})", line):
            kind = "code"
            fence = re.match(r"^ {0,3}(`{3,}|~{3,})", line)[1]
            size = 1
            while index + size < len(lines):
                last = lines[index + size].strip()
                size += 1
                if re.fullmatch(re.escape(fence[0]) + "{" + str(len(fence)) + ",}", last):
                    break
        else:
            kind = "table" if fileFormat == "md" and "|" in line and index + 1 < len(lines) and re.match(r"^\s*\|?\s*:?-{3,}", lines[index + 1]) else "paragraph"
            size = 1
            while index + size < len(lines) and lines[index + size].strip():
                nextLine = lines[index + size]
                if fileFormat == "md" and re.match(r"^ {0,3}(?:#{1,6}\s|`{3,}|~{3,})", nextLine):
                    break
                size += 1
        offset += sum(len(value) for value in lines[index:index + size])
        index += size
        blocks.append({"blockId": len(blocks), "type": kind, "start": start, "end": offset,
                       "headingPath": [title for _, title in headings], "lineStart": firstLine, "lineEnd": index})
        if len(blocks) > blockLimit:
            raise ApiError(413, "tooManyBlocks", "每份资料最多 10000 个结构块")
    return blocks


def lineStarts(content: str) -> list[int]:
    return [0] + [match.end() for match in re.finditer("\n", content)]


def sourcePoint(block: dict, offset: int, endPoint: bool = False) -> dict:
    source = block["source"]
    position = min(max(offset - block["start"], 0), block["end"] - block["start"])
    if source["format"] == "pdf":
        return {"page": source["page"], "block": source["block"], "character": source["character"] + position}
    if "paragraph" in source:
        return {"paragraph": source["paragraph"], "character": position}

    cells = source["cells"]
    if endPoint:
        cell = next((item for item in reversed(cells) if item["start"] < position), cells[0])
    else:
        cell = next((item for item in cells if position < item["end"]), cells[-1])
    return {"table": source["table"], "row": source["row"], "column": cell["column"],
            "character": min(max(position - cell["start"], 0), cell["end"] - cell["start"])}


def locator(starts: list[int], start: int, end: int, headingPath: list[str], blocks: list[dict] | None = None) -> dict:
    result = {"start": start, "end": end, "lineStart": bisect_right(starts, start),
              "lineEnd": bisect_right(starts, max(start, end - 1)), "headingPath": headingPath}
    if end > start and blocks and "source" in blocks[0]:
        first = bisect_right(blocks, start, key=lambda block: block["end"])
        last = bisect_left(blocks, end, key=lambda block: block["start"]) - 1
        if first <= last:
            result["source"] = {"format": blocks[first]["source"]["format"], "start": sourcePoint(blocks[first], start),
                                "end": sourcePoint(blocks[last], end, endPoint=True)}
    return result


def splitRanges(blocks: list[dict], maximum: int, overlap: int = 0) -> list[tuple[int, int]]:
    """先合并完整段落；只有单块过长才用有重叠的原文窗口。"""
    ranges = []
    start = end = None
    for block in blocks:
        if start is not None and block["end"] - start > maximum:
            ranges.append((start, end))
            start = end = None
        position = block["start"]
        while block["end"] - position > maximum:
            ranges.append((position, position + maximum))
            position += maximum - overlap
        if start is None:
            start = position
        end = block["end"]
    if start is not None:
        ranges.append((start, end))
    return ranges


def createChunks(versionId: UUID, name: str, content: str, blocks: list[dict], stopped: Event) -> list[dict]:
    sections: list[list[dict]] = []
    for block in blocks:
        page = block.get("source", {}).get("page")
        if not sections or block["type"] == "heading" or page != sections[-1][-1].get("source", {}).get("page"):
            sections.append([])
        sections[-1].append(block)
    starts = lineStarts(content)
    chunks = []
    ordinals = {"parent": 0, "chunk": 0}

    def add(kind: str, start: int, end: int, path: list[str], parentId: UUID | None = None, prefix: str = "") -> UUID:
        ordinal = ordinals[kind]
        ordinals[kind] += 1
        identity = uuid5(versionId, f"{kind}:{ordinal}")
        body = content[start:end]
        chunks.append({"id": identity, "kind": kind, "ordinal": ordinal, "parentId": parentId,
                       "start": start, "end": end, "locator": locator(starts, start, end, path, blocks),
                       "searchText": "\n".join([name, *path, prefix, body]) if kind == "chunk" else "",
                       "contentHash": hashlib.sha256(body.encode("utf-8")).hexdigest()})
        return identity

    for section in sections:
        if stopped.is_set():
            raise InterruptedError("资料处理已停止")
        for start, end in splitRanges(section, processingConfig["parentCharacters"]):
            contained = [{**block, "start": max(start, block["start"]), "end": min(end, block["end"])}
                         for block in section if block["start"] < end and block["end"] > start]
            path = contained[0]["headingPath"]
            ranges = splitRanges(contained, processingConfig["chunkCharacters"], processingConfig["overlapCharacters"])
            parentId = add("parent", start, end, path) if len(ranges) > 1 else None
            for childStart, childEnd in ranges:
                # 超长表格窗口的检索文本携带表头，引用仍只指向该窗口的真实正文。
                table = next((block for block in section if block["type"] == "table" and block["start"] < childStart < block["end"]), None)
                prefix = "\n".join(content[table["start"]:table["end"]].splitlines()[:2]) if table else ""
                add("chunk", childStart, childEnd, path, parentId, prefix[:1000])
    return chunks
