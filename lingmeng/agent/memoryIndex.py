"""项目记忆的 Markdown 条目定位。活动正文只在 memory.md，索引只保留指纹和出处。"""

import hashlib
import json
import re
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from datetime import datetime
from typing import Literal
from uuid import UUID, uuid4

from pydantic import Field

from lingmeng.apiErrors import ApiError
from lingmeng.knowledge.parsing import parseBlocks
from lingmeng.nodes.nodeModels import DataModel, Utf8Text


Importance = Literal["normal", "important"]


class MemorySource(DataModel):
    conversationId: UUID
    messageId: Utf8Text = Field(min_length=1, max_length=200)


class MemoryEntry(DataModel):
    memoryId: UUID = Field(default_factory=uuid4)
    fingerprint: str
    importance: Importance = "normal"
    source: MemorySource | None = None
    needsReview: bool = False


class ArchivedMemory(DataModel):
    entry: MemoryEntry
    text: Utf8Text
    heading: list[str]
    archivedAt: datetime
    offset: int = Field(default=0, ge=0)
    remainingHash: str | None = None


class MemoryIndex(DataModel):
    fileRevision: str
    previousFileRevision: str | None = None
    revision: str
    entries: list[MemoryEntry] = Field(default_factory=list)
    archived: list[ArchivedMemory] = Field(default_factory=list)
    lastCommand: UUID | None = None
    lastRequestHash: str | None = None
    lastResult: dict = Field(default_factory=dict)


@dataclass
class MemoryBlock:
    start: int
    end: int
    text: str
    heading: list[str]

    @property
    def fingerprint(self) -> str:
        normalized = self.text.replace("\r\n", "\n").replace("\r", "\n")
        data = json.dumps([self.heading, normalized], ensure_ascii=False)
        return hashlib.sha256(data.encode()).hexdigest()


def memoryBlocks(content: str) -> list[MemoryBlock]:
    """复用资料解析器的标题与围栏边界，段落中另按顶层列表项拆分，保留原文偏移。"""
    blocks = []
    for part in parseBlocks(content, "md"):
        if part["type"] == "heading":
            continue
        start, end = part["start"], part["end"]
        cuts = [start]
        if part["type"] == "paragraph":
            matches = list(re.finditer(r"(?m)^( {0,3})(?:[-+*]|\d+[.)])[ \t]+", content[start:end]))
            if matches:
                indent = min(len(match[1]) for match in matches)
                cuts.extend(start + match.start() for match in matches if match.start() and len(match[1]) == indent)
        for left, right in zip(cuts, [*cuts[1:], end]):
            blocks.append(MemoryBlock(left, right, content[left:right].rstrip("\r\n"), part["headingPath"]))
    return blocks


def reconcileEntries(
    previous: list[MemoryEntry], blocks: list[MemoryBlock], source: MemorySource | None = None,
    importance: Importance | None = None, *, manualChange: bool = False,
) -> list[MemoryEntry]:
    """精确匹配可保留重排前的身份。只有位置和前后邻居都对得上时才视为原地修改。"""
    byText = defaultdict(deque)
    for index, entry in enumerate(previous):
        byText[entry.fingerprint].append(index)
    fingerprints = [block.fingerprint for block in blocks]
    # 手工增删同一分节的重复文本后，无法判断保留的是哪份原话。
    counts = Counter(fingerprints)
    ambiguous = {
        key for key, positions in byText.items()
        if len(positions) > counts[key] or (manualChange and len(positions) < counts[key])
    }
    matched = [byText[key].popleft() if byText[key] else None for key in fingerprints]
    remaining = {index for indexes in byText.values() for index in indexes}
    entries = []
    for pos, fingerprint in enumerate(fingerprints):
        old = matched[pos]
        if old is not None:
            item = previous[old]
            if fingerprint in ambiguous and item.source:
                item = item.model_copy(update={"source": None, "needsReview": True})
            entries.append(item)
            continue
        adjacent = (len(previous) == len(blocks) and pos in remaining
                    and (pos == 0 or matched[pos - 1] == pos - 1)
                    and (pos + 1 == len(blocks) or matched[pos + 1] == pos + 1))
        item = MemoryEntry(fingerprint=fingerprint, source=source, needsReview=manualChange and bool(remaining))
        if adjacent:
            item.memoryId = previous[pos].memoryId
            item.importance = previous[pos].importance
        if importance:
            item.importance = importance
        entries.append(item)
    return entries


def entryPosition(index: MemoryIndex, memoryId: UUID) -> int:
    for pos, entry in enumerate(index.entries):
        if entry.memoryId == memoryId:
            return pos
    raise ApiError(404, "memoryEntryMissing", "当前项目没有这条生效记忆，请刷新目录")


def restoreContent(content: str, item: ArchivedMemory) -> str:
    """正文已编辑时恢复到原分节末尾，必要时重建标题路径。"""
    parts = parseBlocks(content, "md")
    insertion = 0 if not item.heading else None
    for part in parts:
        if part["headingPath"] == item.heading:
            insertion = part["end"]
    newline = "\r\n" if "\r\n" in content else "\n"
    text = item.text.rstrip("\r\n")
    if insertion is None:
        insertion = len(content)
        titles = ["#" * (i + 1) + " " + title for i, title in enumerate(item.heading)]
        text = newline.join([*titles, "", text])
    before = content[:insertion]
    gap = "" if not before else newline if before.endswith("\n") else newline * 2
    return before + gap + text + newline + content[insertion:]
