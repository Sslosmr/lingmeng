"""项目长期记忆的唯一正文是项目目录内的 UTF-8 Markdown。"""

import hashlib
import os
import stat
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Annotated
from uuid import UUID

from pydantic import Field, SerializerFunctionWrapHandler, StrictBool, model_serializer, model_validator
from sqlalchemy import update
from sqlalchemy.engine import Connection, Engine

from apiErrors import ApiError
from commandExecutor import CommandExecutor, CommandOutcome, readProject
from models import projects
from nodeModels import DataModel, Utf8Text
from schemas import CommandInput


maxMemoryBytes = 32 * 1024
RevisionHash = Annotated[str, Field(strict=True, pattern=r"^[a-f0-9]{64}$")]


class MemoryEdit(DataModel):
    expectedRevision: RevisionHash
    content: Annotated[Utf8Text, Field(max_length=maxMemoryBytes)]


class MemoryCommand(MemoryEdit, CommandInput):
    pass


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
        for field in ("edits", "append", "content"):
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


def writeMemoryFile(path: Path, data: bytes, expectedRevision: str | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, prefix="memory", delete=False) as output:
            temporary = Path(output.name)
            output.write(data)
            output.flush()
            os.fsync(output.fileno())
        if expectedRevision is None:
            # 迁移只发布新文件，重试时绝不替换用户已经编辑的版本。
            os.link(temporary, path)
        else:
            if readMemoryFile(path)["revision"] != expectedRevision:
                raise ApiError(409, "memoryRevisionConflict", "项目记忆已更新，请重新读取后合并")
            temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def readProjectMemory(engine: Engine, root: Path, projectId: UUID, *, forAgent: bool = False) -> dict:
    with engine.connect() as connection:
        enabled = readProject(connection, projectId)["agentMemoryEnabled"]
    if forAgent and not enabled:
        return {"enabled": False}
    return {"enabled": enabled, **readMemoryFile(memoryPath(root, projectId))}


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
    if extra.startswith("\n") and not prefix.endswith("\n\n"):
        prefix += "\n"
    return prefix + extra.lstrip("\n") + "\n"


def changeProjectMemory(
    commands: CommandExecutor, root: Path, projectId: UUID,
    request: MemoryCommand | AgentMemoryCommand, *, forAgent: bool = False,
) -> tuple[int, dict]:
    fullContent = request.content if isinstance(request, MemoryCommand) else request.content
    if fullContent is not None and len(fullContent.encode("utf-8")) > maxMemoryBytes:
        raise ApiError(413, "memoryTooLarge", "项目记忆最多 32 KiB，请合并或精简现有约定")

    def apply(connection: Connection, project: dict | None) -> CommandOutcome:
        if forAgent and not project["agentMemoryEnabled"]:
            raise ApiError(409, "projectMemoryDisabled", "项目记忆已关闭")
        path = memoryPath(root, projectId)
        current = readMemoryFile(path)
        if fullContent is not None:
            data = fullContent.encode("utf-8")
            revision = hashlib.sha256(data).hexdigest()
            # 文件可能已替换而数据库回执尚未提交。目标已生效时补记回执，无需再次写入。
            if current["revision"] != revision:
                if current["revision"] != request.expectedRevision:
                    raise ApiError(409, "memoryRevisionConflict", "项目记忆已更新，请重新读取后合并")
                writeMemoryFile(path, data, current["revision"])
            result = {"commandId": str(request.commandId), "revision": revision}
            if forAgent:
                result["mode"] = "replace"
            return CommandOutcome(projectId, None, {}, result, 200)

        assert isinstance(request, AgentMemoryCommand)
        if current["revision"] != request.expectedRevision:
            raise ApiError(409, "memoryRevisionConflict", "项目记忆已更新，请调用 readProjectMemory 读取最新版本后再修改")
        if request.edits is not None:
            updatedText = applyMemoryEdits(current["content"], request.edits)
            summary = {"mode": "edits", "editCount": len(request.edits)}
        else:
            assert request.append is not None
            updatedText = applyMemoryAppend(current["content"], request.append)
            summary = {"mode": "append"}
        data = updatedText.encode("utf-8")
        if len(data) > maxMemoryBytes:
            raise ApiError(413, "memoryTooLarge", "修改后的项目记忆超过 32 KiB，请合并或精简现有约定")
        revision = hashlib.sha256(data).hexdigest()
        if revision != current["revision"]:
            writeMemoryFile(path, data, current["revision"])
        result = {"commandId": str(request.commandId), "revision": revision, **summary}
        return CommandOutcome(projectId, None, {}, result, 200)

    return commands.execute(projectId, request, "projectMemorySaved", str(projectId), apply)
