"""项目长期记忆的唯一正文是项目目录内的 UTF-8 Markdown。"""

import hashlib
import json
import os
import stat
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Annotated, Literal
from uuid import UUID

from pydantic import Field, SerializerFunctionWrapHandler, StrictBool, StrictInt, ValidationError, model_serializer, model_validator
from sqlalchemy import func, select, update
from sqlalchemy.engine import Connection, Engine

from lingmeng.agent.agentInputs import textPage, toolResultBytes
from lingmeng.apiErrors import ApiError
from lingmeng.canvas.commandExecutor import CommandExecutor, CommandOutcome, readProject
from lingmeng.agent.memoryIndex import ArchivedMemory, Importance, MemoryBlock, MemoryEntry, MemoryIndex, MemorySource, entryPosition, memoryBlocks, reconcileEntries, restoreContent
from lingmeng.models import agentConversations, agentMessages, assets, projects
from lingmeng.nodes.nodeModels import DataModel, Utf8Text
from lingmeng.schemas import CommandInput


maxMemoryBytes = 32 * 1024
RevisionHash = Annotated[str, Field(strict=True, pattern=r"^[a-f0-9]{64}$")]


class MemoryEdit(DataModel):
    expectedRevision: RevisionHash
    content: Annotated[Utf8Text, Field(max_length=maxMemoryBytes)]


class MemoryCommand(MemoryEdit, CommandInput):
    pass


class MemoryEntryCommand(CommandInput):
    expectedRevision: RevisionHash
    memoryId: UUID
    action: Literal["important", "normal", "archive", "restore"]
    confirmed: StrictBool = False


class MemoryRead(DataModel):
    memoryId: UUID | None = None
    includeSource: StrictBool = False
    mode: Literal["markdown", "index"] = "markdown"
    offset: StrictInt = Field(default=0, ge=0)
    limit: StrictInt = Field(default=8000, ge=1, le=16000)

    @model_validator(mode="after")
    def validateRead(self) -> "MemoryRead":
        if self.includeSource and not self.memoryId:
            raise ValueError("回读原话须指定 memoryId")
        if self.memoryId and self.mode == "index":
            raise ValueError("读取单条记忆不能同时翻阅目录")
        return self


class MemoryReplacement(DataModel):
    oldText: Annotated[
        Utf8Text,
        Field(min_length=1, max_length=maxMemoryBytes, description="待匹配的原文片段，须在当前项目记忆中唯一出现。"),
    ]
    newText: Annotated[
        Utf8Text,
        Field(max_length=maxMemoryBytes, description="替换后的新文本；传空字符串表示删除 oldText。"),
    ]

    @model_validator(mode="after")
    def validateChange(self) -> "MemoryReplacement":
        if self.oldText == self.newText:
            raise ValueError("oldText 与 newText 相同，无需替换")
        return self


class AgentMemoryEdit(DataModel):
    expectedRevision: RevisionHash = Field(description="修改前读取到的 64 位 SHA-256 版本号。")
    importance: Importance | None = Field(default=None, description="仅对新增或修改的条目生效，用户明确强调长期固定约定时用 important。")
    sourceMessageId: Utf8Text | None = Field(default=None, min_length=1, max_length=200, description="本轮明确提出长期约定的用户消息 ID，默认本轮原始消息。")
    edits: list[MemoryReplacement] | None = Field(
        default=None, min_length=1, max_length=20,
        description="针对性局部修改：按顺序将唯一匹配的 oldText 替换为 newText（newText 为空字符串即删除该条）。",
    )
    append: Annotated[Utf8Text, Field(min_length=1, max_length=maxMemoryBytes)] | None = Field(
        default=None,
        description="在记忆文档末尾直接追加新条目（自动处理换行，适合单纯新增约定）。",
    )
    content: Annotated[Utf8Text, Field(max_length=maxMemoryBytes)] | None = Field(
        default=None,
        description="整篇覆盖保存完整 Markdown；仅在清空全部记忆（传空字符串）、首次建立分节结构或大幅重排合并全文时使用。",
    )

    @model_validator(mode="after")
    def validateMode(self) -> "AgentMemoryEdit":
        provided = [name for name in ("edits", "append", "content") if getattr(self, name) is not None]
        if len(provided) != 1:
            raise ValueError("edits、append、content 必须且只能指定其中一种修改方式")
        if self.append is not None and not self.append.strip():
            raise ValueError("append 追加内容不能全为空白字符")
        return self

    @model_serializer(mode="wrap")
    def serializeCompact(self, serializer: SerializerFunctionWrapHandler) -> dict:
        value = serializer(self)
        # 省略未使用的可选字段，保持历史 content 请求的命令哈希完全一致。
        for field in ("edits", "append", "content", "importance", "sourceMessageId"):
            if getattr(self, field) is None:
                value.pop(field, None)
        return value


class AgentMemoryCommand(AgentMemoryEdit, CommandInput):
    pass


class MemorySettings(CommandInput):
    enabled: StrictBool


def memoryPath(root: Path, projectId: UUID) -> Path:
    path = root / "projectMemories" / str(projectId) / "memory.md"
    if path.resolve() != path:
        raise ApiError(409, "invalidMemoryPath", "项目记忆路径不能指向链接")
    return path


def readMemoryFile(path: Path) -> dict:
    try:
        if not stat.S_ISREG(path.stat().st_mode):
            raise ApiError(409, "invalidMemoryPath", "项目记忆必须是普通文件")
        with path.open("rb") as source:
            raw = source.read(maxMemoryBytes + 1)
    except FileNotFoundError:
        raw = b""
    if len(raw) > maxMemoryBytes:
        raise ApiError(413, "memoryTooLarge", "项目记忆超过 32 KiB，请整理磁盘上的 Markdown 后重试")
    try:
        content = raw.decode("utf-8-sig")
    except UnicodeError:
        raise ApiError(422, "invalidMemoryEncoding", "项目记忆必须是 UTF-8 Markdown") from None
    if "\x00" in content:
        raise ApiError(422, "invalidMemoryContent", "项目记忆不能包含空字符")
    return {"content": content, "revision": hashlib.sha256(raw).hexdigest()}


def publishFile(path: Path, data: bytes, *, expectedRevision: str | None = None, exclusive: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, prefix="memory", delete=False) as output:
            temporary = Path(output.name)
            output.write(data)
            output.flush()
            os.fsync(output.fileno())
        if exclusive:
            # 迁移只发布新文件，重试时绝不替换用户已经编辑的版本。
            os.link(temporary, path)
        else:
            if expectedRevision is not None and readMemoryFile(path)["revision"] != expectedRevision:
                raise ApiError(409, "memoryRevisionConflict", "项目记忆已更新，请重新读取后合并")
            temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def writeMemoryFile(path: Path, data: bytes, expectedRevision: str | None = None) -> None:
    publishFile(path, data, expectedRevision=expectedRevision, exclusive=expectedRevision is None)


def indexPaths(path: Path) -> tuple[Path, Path]:
    index = path.with_name("memoryIndex.json")
    pending = path.with_name("memoryPending.json")
    for target in (index, pending):
        if target.resolve() != target or (target.exists() and not target.is_file()):
            raise ApiError(409, "invalidMemoryPath", "记忆索引路径无效")
    return index, pending


def readIndex(path: Path) -> MemoryIndex:
    try:
        return MemoryIndex.model_validate_json(path.read_bytes())
    except ValidationError:
        raise ApiError(409, "memoryIndexInvalid", "项目记忆索引损坏，请核对原文件和备份。未覆盖原数据。") from None


def loadMemory(path: Path) -> tuple[str, list[MemoryBlock], MemoryIndex]:
    """在项目行锁内装配正文与索引，恢复写入正文后、发布索引前的中断。"""
    file = readMemoryFile(path)
    content, revision = file["content"], file["revision"]
    target, pending = indexPaths(path)
    if pending.exists():
        staged = readIndex(pending)
        if staged.fileRevision == revision:
            pending.replace(target)
        elif staged.previousFileRevision == revision:
            pending.unlink()
        else:
            raise ApiError(409, "memoryRecoveryConflict", "记忆写入中断后正文又有变更，请核对原文件和待发布索引。已保留两份数据。")
    index = readIndex(target) if target.exists() else MemoryIndex(fileRevision=revision, revision=revision)
    blocks = memoryBlocks(content)
    if index.fileRevision != revision or (not target.exists() and blocks):
        # 文件被用户直接编辑过，按正文精确匹配，变动部分不沿用旧出处。
        index.entries = reconcileEntries(index.entries, blocks, manualChange=target.exists())
        index.fileRevision = index.revision = revision
        index.lastCommand = None
        index.lastRequestHash = None
        index.lastResult = {}
        publishFile(target, index.model_dump_json().encode())
    if len(blocks) != len(index.entries) or any(block.fingerprint != entry.fingerprint for block, entry in zip(blocks, index.entries)):
        raise ApiError(409, "memoryIndexMismatch", "记忆条目与原文不一致，请检查索引")
    return content, blocks, index


def saveMemory(path: Path, data: bytes | None, index: MemoryIndex, commandId: UUID, requestHash: str, result: dict) -> None:
    target, pending = indexPaths(path)
    before = index.fileRevision
    index.previousFileRevision = before
    if data is not None:
        index.fileRevision = hashlib.sha256(data).hexdigest()
    # 标记重要性也需要失效旧的确认请求。使用频次独立于编辑版本。
    index.revision = hashlib.sha256(f"{index.fileRevision}:{commandId}".encode()).hexdigest()
    result.update(commandId=str(commandId), revision=index.revision)
    index.lastCommand = commandId
    index.lastRequestHash = requestHash
    index.lastResult = result
    raw = index.model_dump_json().encode()
    if data is not None:
        publishFile(pending, raw)
        try:
            writeMemoryFile(path, data, before)
        except ApiError:
            # 版本检查在替换正文前失败，暂存索引尚未生效。
            pending.unlink(missing_ok=True)
            raise
        pending.replace(target)
    else:
        if readMemoryFile(path)["revision"] != before:
            raise ApiError(409, "memoryRevisionConflict", "项目记忆已更新，请重新读取后合并")
        publishFile(target, raw)


def usageByEntry(connection: Connection, projectId: UUID) -> dict:
    """成功按条读取才留下使用标识。同一 run 的重读、翻页和恢复只算一次。"""
    entry = agentMessages.c.toolArgs["memoryId"].astext
    uses = select(entry.label("memoryId"), agentMessages.c.runId, func.min(agentMessages.c.createdAt).label("usedAt")).join(
        agentConversations, agentConversations.c.id == agentMessages.c.conversationId,
    ).where(
        agentConversations.c.projectId == projectId, agentMessages.c.role == "tool",
        agentMessages.c.toolName == "readProjectMemory", entry.is_not(None),
    ).group_by(entry, agentMessages.c.runId).subquery()
    rows = connection.execute(select(uses.c.memoryId, func.count(), func.max(uses.c.usedAt)).group_by(uses.c.memoryId))
    return {key: (count, last.isoformat()) for key, count, last in rows}


def entryInfo(entry: MemoryEntry, usage: dict | None) -> dict:
    key = str(entry.memoryId)
    sourceStatus = "linked" if entry.source else "unverified" if entry.needsReview else "manual"
    info = {"memoryId": key, "importance": entry.importance, "sourceStatus": sourceStatus}
    if usage is not None:
        count, last = usage.get(key, (0, None))
        info.update(useCount=count, lastUsedAt=last)
    return info


def readProjectMemory(engine: Engine, root: Path, projectId: UUID, *, forAgent: bool = False) -> dict:
    with engine.begin() as connection:
        enabled = readProject(connection, projectId, lock=True)["agentMemoryEnabled"]
        if forAgent and not enabled:
            return {"enabled": False}
        content, blocks, index = loadMemory(memoryPath(root, projectId))
        size = len(content.encode())
        nearLimit = size * 5 >= maxMemoryBytes * 4
        # 日常装配只用正文和目录，无需在每轮预算计算和发请求时扫描项目的使用记录。
        usage = None
        if (not forAgent or nearLimit) and (index.entries or index.archived):
            usage = usageByEntry(connection, projectId)
    entries = [{**entryInfo(entry, usage), "heading": block.heading, "text": block.text}
               for entry, block in zip(index.entries, blocks, strict=True)]
    candidates = []
    if nearLimit:
        normal = [item for item in entries if item["importance"] == "normal"]
        normal.sort(key=lambda item: (item["useCount"], item["lastUsedAt"] or ""))
        candidates = [item["memoryId"] for item in normal[:3]]
    result = {"enabled": enabled, "revision": index.revision, "entries": entries, "byteSize": size,
              "maxBytes": maxMemoryBytes, "archiveCandidates": candidates}
    if not forAgent:
        result["content"] = content
        result["archived"] = [{**entryInfo(item.entry, usage), "text": item.text.rstrip("\r\n"), "heading": item.heading,
                               "archivedAt": item.archivedAt.isoformat()} for item in reversed(index.archived)]
    return result


def sourceMessage(connection: Connection, projectId: UUID, messageId: str, *, conversationId: UUID | None = None,
                  runId: UUID | None = None) -> dict | None:
    query = select(agentMessages.c.conversationId, agentMessages.c.content, agentMessages.c.inputSnapshot).join(
        agentConversations, agentConversations.c.id == agentMessages.c.conversationId,
    ).where(agentConversations.c.projectId == projectId, agentMessages.c.graphMessageId == messageId,
            agentMessages.c.role == "user")
    if runId:
        query = query.where(agentMessages.c.runId == runId)
    if conversationId:
        query = query.where(agentMessages.c.conversationId == conversationId)
    return connection.execute(query).mappings().one_or_none()


def memorySource(connection: Connection, projectId: UUID, entry: MemoryEntry) -> dict:
    link = entry.source
    if not link:
        return {"status": "unverified" if entry.needsReview else "manual"}
    row = sourceMessage(connection, projectId, link.messageId, conversationId=link.conversationId)
    if not row:
        return {"status": "unavailable"}
    references = (row["inputSnapshot"] or {}).get("references", [])
    original = {UUID(ref["asset"]["id"]): ref["asset"] for ref in references if ref.get("asset")}
    available = {}
    if original:
        rows = connection.execute(select(assets.c.id, assets.c.sha256, assets.c.mediaType).where(
            assets.c.projectId == projectId, assets.c.id.in_(list(original)),
        ))
        for assetId, digest, mediaType in rows:
            if original[assetId].get("sha256") == digest:
                available[assetId] = mediaType
    return {"status": "linked", **link.model_dump(mode="json"), "content": row["content"],
            "assetIds": [str(key) for key in original if key in available],
            "assetTypes": {str(key): kind for key, kind in available.items()},
            "missingAssetCount": len(original) - len(available)}


def memoryPrompt(memory: dict, budget: int) -> str:
    """优先展开重要约定，普通条目只列目录；超长条目和未展示部分可按工具分页。"""
    entries = memory["entries"]
    if not entries:
        return "当前没有生效条目。"
    limit = min(10000, budget // 6)
    lines = [f"已用 {memory['byteSize']}/{maxMemoryBytes} 字节。共 {len(entries)} 条，普通条目为目录线索。"]
    if memory["archiveCandidates"]:
        byId = {entry["memoryId"]: entry for entry in entries}
        lines.append("接近上限。以下普通条目按任务回读次数和最近使用时间排序，建议用户核对后在项目记忆中确认归档。")
        for key in memory["archiveCandidates"]:
            item = byId[key]
            last = (item["lastUsedAt"] or "")[:10]
            lines.append(f"{key}  读取 {item['useCount']} 次" + (f"，最近 {last}" if last else ""))
    size = sum(len(line.encode()) for line in lines)
    for pos, item in enumerate(sorted(entries, key=lambda item: item["importance"] != "important")):
        heading = " / ".join(item["heading"])[:80]
        important = item["importance"] == "important"
        prefix = f"{'重要' if important else '目录'} {item['memoryId']} {heading} "
        remaining = limit - size - len(prefix.encode()) - 16
        if remaining < 32:
            lines.append(f"另有 {len(entries) - pos} 条未展开，请用 readProjectMemory(mode='index') 查阅。")
            break
        text = item["text"]
        visible = text.encode()[:remaining].decode(errors="ignore") if important else text[:min(42, remaining // 4)]
        line = prefix + visible + ("…（节选）" if visible != text else "")
        size += len(line.encode()) + 1
        lines.append(line)
    return "\n".join(lines)


def readMemoryTool(engine: Engine, root: Path, projectId: UUID, request: MemoryRead, maxBytes: int) -> dict:
    with engine.begin() as connection:
        if not readProject(connection, projectId, lock=True)["agentMemoryEnabled"]:
            raise ApiError(409, "projectMemoryDisabled", "项目记忆已关闭")
        content, blocks, index = loadMemory(memoryPath(root, projectId))
        info = {"revision": index.revision, "byteSize": len(content.encode()), "maxBytes": maxMemoryBytes}
        if request.memoryId:
            pos = entryPosition(index, request.memoryId)
            entry, block = index.entries[pos], blocks[pos]
            info.update(entryInfo(entry, usageByEntry(connection, projectId)), heading=" / ".join(block.heading)[:100])
            if request.includeSource:
                source = memorySource(connection, projectId, entry)
                original = source.pop("content", None)
                info["source"] = source
                if original is not None:
                    if toolResultBytes({**info, "content": block.text}) < maxBytes // 2:
                        info["content"] = block.text
                    return textPage(info, original, request.offset, request.limit, maxBytes, "sourceText")
            return textPage(info, block.text, request.offset, request.limit, maxBytes)
        if request.mode == "markdown":
            return textPage(info, content, request.offset, request.limit, maxBytes)
        if request.offset > len(blocks):
            raise ValueError("记忆目录偏移超出范围")
        usage = usageByEntry(connection, projectId)
        page = []
        for pos in range(request.offset, min(len(blocks), request.offset + request.limit)):
            block = blocks[pos]
            item = {**entryInfo(index.entries[pos], usage), "heading": " / ".join(block.heading)[:100], "preview": block.text[:80]}
            if toolResultBytes({**info, "entries": [*page, item], "nextOffset": pos + 1}) > maxBytes:
                if not page:
                    raise ApiError(413, "toolPageTooLarge", "单条记忆目录超过读取预算")
                break
            page.append(item)
        end = request.offset + len(page)
        return {**info, "entries": page, "nextOffset": end if end < len(blocks) else None}


def readEntrySource(engine: Engine, root: Path, projectId: UUID, memoryId: UUID) -> dict:
    with engine.begin() as connection:
        readProject(connection, projectId, lock=True)
        _, _, index = loadMemory(memoryPath(root, projectId))
        return memorySource(connection, projectId, index.entries[entryPosition(index, memoryId)])


def setMemoryEnabled(commands: CommandExecutor, projectId: UUID, request: MemorySettings) -> tuple[int, dict]:
    def apply(connection: Connection, project: dict | None) -> CommandOutcome:
        connection.execute(update(projects).where(projects.c.id == projectId).values(agentMemoryEnabled=request.enabled))
        return CommandOutcome(projectId, None, {}, {"enabled": request.enabled}, 200)

    return commands.execute(projectId, request, "projectMemoryEnabled", str(projectId), apply)


def normalizeNewlines(value: str) -> str:
    return value.replace("\r\n", "\n").replace("\r", "\n")


def applyMemoryEdits(currentContent: str, edits: list[MemoryReplacement]) -> str:
    text = normalizeNewlines(currentContent)
    for edit in edits:
        target = normalizeNewlines(edit.oldText)
        replacement = normalizeNewlines(edit.newText)
        if target == replacement:
            raise ApiError(422, "memoryUnchanged", "替换前后文本相同")
        matches = text.count(target)
        preview = target[:60] + ("…" if len(target) > 60 else "")
        if matches == 0:
            raise ApiError(422, "memoryTargetNotFound", f"未在当前项目记忆中找到待匹配片段：{preview}")
        if matches > 1:
            raise ApiError(
                422, "memoryTargetAmbiguous",
                f"待匹配片段在当前项目记忆中出现 {matches} 次，请补充前后上下文使其唯一：{preview}",
            )
        start = text.index(target)
        end = start + len(target)
        # 删除独占整行的条目且未显式带尾换行时，顺带移除行尾换行，避免留下空行。
        if replacement == "" and not target.endswith("\n"):
            atLineStart = start == 0 or text[start - 1] == "\n"
            if atLineStart and end < len(text) and text[end] == "\n":
                end += 1
        text = text[:start] + replacement + text[end:]
    return text


def applyMemoryAppend(currentContent: str, addition: str) -> str:
    base = normalizeNewlines(currentContent)
    extra = normalizeNewlines(addition).rstrip("\n")
    if not base.strip():
        return extra.lstrip("\n") + "\n"
    prefix = base if base.endswith("\n") else base + "\n"
    if not prefix.endswith("\n\n"):
        prefix += "\n"
    return prefix + extra.lstrip("\n") + "\n"


def changeEntry(content: str, blocks: list[MemoryBlock], index: MemoryIndex, request: MemoryEntryCommand) -> str:
    if request.action == "restore":
        item = next((item for item in index.archived if item.entry.memoryId == request.memoryId), None)
        if not item:
            raise ApiError(404, "archiveMissing", "该归档已不存在")
        if item.remainingHash == hashlib.sha256(content.encode()).hexdigest():
            # 正文未改动时原位还原，连同换行和同名条目的相对顺序一起保留。
            pos = next((i for i, block in enumerate(blocks) if block.start >= item.offset), len(blocks))
            content = content[:item.offset] + item.text + content[item.offset:]
            index.entries.insert(pos, item.entry)
        else:
            if any(entry.fingerprint == item.entry.fingerprint for entry in index.entries):
                raise ApiError(409, "memoryDuplicate", "当前分节中已有相同约定，请先核对正文")
            content = restoreContent(content, item)
            index.entries.append(item.entry)
        index.archived.remove(item)
    else:
        pos = entryPosition(index, request.memoryId)
        entry = index.entries[pos]
        if request.action in {"important", "normal"}:
            entry.importance = request.action
            return content
        if not request.confirmed:
            raise ApiError(422, "archiveConfirmationRequired", "请先确认归档这条记忆")
        if entry.importance == "important":
            raise ApiError(409, "importantMemoryProtected", "重要记忆受保护，请先取消重要标记")
        block = blocks[pos]
        remaining = content[:block.start] + content[block.end:]
        index.archived.append(ArchivedMemory(
            entry=entry, text=content[block.start:block.end], heading=block.heading, archivedAt=datetime.now(timezone.utc),
            offset=block.start, remainingHash=hashlib.sha256(remaining.encode()).hexdigest(),
        ))
        index.entries.pop(pos)
        content = remaining
    return content


def changeProjectMemory(
    commands: CommandExecutor, root: Path, projectId: UUID,
    request: MemoryCommand | AgentMemoryCommand | MemoryEntryCommand, *,
    runId: UUID | None = None, inputMessageId: str | None = None,
) -> tuple[int, dict]:
    operation = "projectMemoryEntry" if isinstance(request, MemoryEntryCommand) else "projectMemorySaved"
    _, requestHash = commands.identity(projectId, request, operation, str(projectId))

    def apply(connection: Connection, project: dict | None) -> CommandOutcome:
        agent = isinstance(request, AgentMemoryCommand)
        if agent and not project["agentMemoryEnabled"]:
            raise ApiError(409, "projectMemoryDisabled", "项目记忆已关闭")
        path = memoryPath(root, projectId)
        content, blocks, index = loadMemory(path)
        if index.lastCommand == request.commandId:
            # 两份文件已发布、数据库回执未提交时，补记原结果，不再次追加或归档。
            if index.lastRequestHash != requestHash:
                raise ApiError(409, "commandIdConflict", "同一命令身份不能更换请求内容")
            return CommandOutcome(projectId, None, {}, index.lastResult, 200)
        if request.expectedRevision != index.revision:
            raise ApiError(409, "memoryRevisionConflict", "项目记忆已更新，请重新读取最新版本后再操作")

        result = {}
        source = None
        importance = None
        if isinstance(request, MemoryEntryCommand):
            updated = changeEntry(content, blocks, index, request)
            result.update(action=request.action, memoryId=str(request.memoryId))
        else:
            if agent:
                messageId = request.sourceMessageId or inputMessageId
                if not runId or not messageId:
                    raise ApiError(422, "memorySourceMissing", "写入记忆需要本轮用户原话")
                row = sourceMessage(connection, projectId, messageId, runId=runId)
                if not row:
                    raise ApiError(422, "memorySourceMissing", "只能关联当前项目本轮的真实用户消息")
                source = MemorySource(conversationId=row["conversationId"], messageId=messageId)
                importance = request.importance
            if request.content is not None:
                updated = request.content
                if agent:
                    result["mode"] = "replace"
            elif request.edits is not None:
                updated = applyMemoryEdits(content, request.edits)
                result.update(mode="edits", editCount=len(request.edits))
            else:
                updated = applyMemoryAppend(content, request.append)
                result["mode"] = "append"
        data = None
        if updated != content:
            # 归档和恢复保留已有文件的 UTF-8 BOM，避免额外改变用户的编辑器格式。
            preserveBom = (isinstance(request, MemoryEntryCommand)
                           and hashlib.sha256(content.encode("utf-8-sig")).hexdigest() == index.fileRevision)
            data = updated.encode("utf-8-sig" if preserveBom else "utf-8")
            if len(data) > maxMemoryBytes:
                raise ApiError(413, "memoryTooLarge", "项目记忆最多 32 KiB，请在项目记忆中核对低频普通条目并确认归档后再保存")
            previous = {item.memoryId: item.fingerprint for item in index.entries}
            index.entries = reconcileEntries(index.entries, memoryBlocks(updated), source, importance,
                                             manualChange=isinstance(request, MemoryCommand))
            if isinstance(request, MemoryEntryCommand):
                # 归档或恢复不能意外合并相邻 Markdown 块，或改变其他条目的归属。
                if previous != {item.memoryId: item.fingerprint for item in index.entries}:
                    raise ApiError(409, "memoryStructureChanged", "移动会改变其他记忆的分段，请先整理 Markdown 分隔空行")
            elif agent:
                result["memoryIds"] = [str(item.memoryId) for item in index.entries
                                       if previous.get(item.memoryId) != item.fingerprint]
        saveMemory(path, data, index, request.commandId, requestHash, result)
        return CommandOutcome(projectId, None, {}, result, 200)

    return commands.execute(projectId, request, operation, str(projectId), apply)
