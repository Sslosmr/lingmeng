"""一个应用内入库槽。每次持久步骤都核对文档目标，重启后由用户继续。"""

import asyncio
import hashlib
import logging
from threading import Event
from uuid import UUID, uuid4

from sqlalchemy import bindparam, func, select, update
from sqlalchemy.dialects.postgresql import insert

from lingmeng.apiErrors import ApiError
from lingmeng.canvas.commandExecutor import CommandOutcome, appendEvent, readProject
from lingmeng.knowledge.embedding import embeddingProfile, normalizeQuery
from lingmeng.knowledge.lexical import lexicalTokens
from lingmeng.knowledge.parsing import createChunks, decodeText, documentParsers, parseBlocks, processingConfigFor
from lingmeng.knowledge.parserProcess import parseDocument
from lingmeng.knowledge.service import KnowledgeService, readDocument, readVersion, versionColumns, versionDto
from lingmeng.models import knowledgeChunks, knowledgeDocuments, knowledgeVersions, projects
from lingmeng.schemas import CommandInput


class KnowledgeIndexer:
    def __init__(self, service: KnowledgeService) -> None:
        self.service = service
        self.lock = asyncio.Lock()
        self.task: asyncio.Task | None = None
        self.versionId: UUID | None = None
        self.stopped = Event()
        self.closing = False

    def recover(self) -> None:
        with self.service.engine.begin() as connection:
            connection.execute(update(knowledgeVersions).where(knowledgeVersions.c.status == "running").values(
                status="interrupted", error="服务已重启，请手动继续", updatedAt=func.now(),
            ))

    def claim(self, projectId: UUID, versionId: UUID, request: CommandInput, available: bool, pendingOnly: bool) -> tuple[int, dict]:
        def apply(connection, project) -> CommandOutcome:
            # 放在命令回调内：旧请求先返回原回执，只有新请求需要取得执行槽。
            if not available:
                raise ApiError(409, "knowledgeBusy", "另一份资料正在处理，请稍后点击开始")
            version = readVersion(connection, projectId, versionId)
            document = readDocument(connection, projectId, version["documentId"])
            if document["latestVersionId"] != versionId or document["disabledAt"]:
                raise ApiError(409, "knowledgeObsolete", "资料已被替换或停用，不能处理旧目标")
            if version["parseReport"].get("warnings") and not version["parseReport"].get("confirmed"):
                raise ApiError(409, "knowledgeScopeUnconfirmed", "须确认解析范围后继续，已取消的资料请重新上传")
            # 调用方已确认本进程执行槽为空；running 可来自上次结束时数据库暂不可用。
            allowed = {"pending"} if pendingOnly else {"pending", "failed", "interrupted", "cancelled", "running"}
            if version["status"] not in allowed:
                raise ApiError(409, "knowledgeStateConflict", "当前版本无需开始或继续")
            if version["processingConfig"] != processingConfigFor(version["format"]):
                raise ApiError(409, "knowledgeConfigChanged", "处理配置已改变，请通过替换资料创建新版本")
            if version["embeddingConfig"] is not None:
                if version["embeddingConfig"] != embeddingProfile:
                    raise ApiError(409, "knowledgeConfigChanged", "向量配置已改变，请重新处理资料")
                if not self.service.embeddings.configured:
                    raise ApiError(503, "embeddingNotConfigured", "请配置 embeddingApiKey 后继续向量处理")
            row = connection.execute(update(knowledgeVersions).where(knowledgeVersions.c.id == versionId).values(
                status="running", phase="chunk" if version["content"] is not None else "parse", error=None, updatedAt=func.now(),
            ).returning(*versionColumns())).mappings().one()
            result = {"version": versionDto(dict(row))}
            return CommandOutcome(projectId, "knowledgeVersionUpdated", result, result, 202)

        return self.service.commands.execute(projectId, request, "knowledgeStarted", str(versionId), apply)

    async def start(self, projectId: UUID, versionId: UUID, request: CommandInput, pendingOnly: bool = False) -> tuple[int, dict]:
        async with self.lock:
            # ACT: 一个进程只执行一份资料；繁忙时保留 pending，不建立另一套后台队列。
            available = not self.closing and (self.task is None or self.task.done())
            result = await asyncio.to_thread(self.claim, projectId, versionId, request, available, pendingOnly)
            current = await asyncio.to_thread(self.service.getVersion, projectId, versionId)
            # 相同 commandId 重放只核实原回执，不重新启动已结束的版本。
            if available and current["status"] == "running":
                self.stopped = Event()
                self.versionId = versionId
                self.task = asyncio.create_task(self.execute(projectId, versionId, self.stopped))
            return result

    def cancelVersion(self, projectId: UUID, versionId: UUID, request: CommandInput) -> tuple[int, dict]:
        def apply(connection, project) -> CommandOutcome:
            version = readVersion(connection, projectId, versionId, includeContent=False)
            if version["status"] == "ready":
                raise ApiError(409, "knowledgeStateConflict", "已发布资料请使用停用操作")
            running = version["status"] == "running"
            row = connection.execute(update(knowledgeVersions).where(knowledgeVersions.c.id == versionId).values(
                status="running" if running else "cancelled", phase="cancelling" if running else version["phase"],
                error="用户取消处理", updatedAt=func.now(),
            ).returning(*versionColumns())).mappings().one()
            result = {"version": versionDto(dict(row))}
            return CommandOutcome(projectId, "knowledgeVersionUpdated", result, result, 200)

        return self.service.commands.execute(projectId, request, "knowledgeCancelled", str(versionId), apply)

    async def cancel(self, projectId: UUID, versionId: UUID, request: CommandInput) -> tuple[int, dict]:
        result = await asyncio.to_thread(self.cancelVersion, projectId, versionId, request)
        current = await asyncio.to_thread(self.service.getVersion, projectId, versionId)
        if self.versionId == versionId and current["phase"] == "cancelling":
            self.stopped.set()
        return result

    def requireTarget(self, connection, projectId: UUID, versionId: UUID, stopped: Event) -> dict:
        readProject(connection, projectId, lock=True)
        version = readVersion(connection, projectId, versionId, includeContent=False)
        document = readDocument(connection, projectId, version["documentId"])
        if stopped.is_set() or version["phase"] == "cancelling" or document["disabledAt"] or document["latestVersionId"] != versionId:
            raise InterruptedError("资料已取消、停用或被新版本替换")
        if version["status"] != "running":
            raise InterruptedError("资料不再处于执行状态")
        return version

    def saveProgress(self, connection, projectId: UUID, versionId: UUID, **changes) -> None:
        row = connection.execute(update(knowledgeVersions).where(knowledgeVersions.c.id == versionId).values(
            **changes, updatedAt=func.now(),
        ).returning(*versionColumns())).mappings().one()
        appendEvent(connection, projectId, "knowledgeVersionUpdated", {"version": versionDto(dict(row))})

    def build(self, projectId: UUID, versionId: UUID, stopped: Event) -> None:
        with self.service.engine.connect() as connection:
            version = readVersion(connection, projectId, versionId)
        content, blocks = version["content"], version["blocks"]
        if content is None:
            source = self.service.sourcePath(version["storageKey"])
            report = {}
            if version["format"] in documentParsers:
                parsed = parseDocument(source, version["format"], version["sha256"], stopped)
                content, blocks, report = parsed["content"], parsed["blocks"], parsed["report"]
            else:
                raw = source.read_bytes()
                if hashlib.sha256(raw).hexdigest() != version["sha256"]:
                    raise ApiError(409, "knowledgeSourceChanged", "原件缺失或内容已改变，不能继续原版本")
                content = decodeText(raw)
                blocks = parseBlocks(content, version["format"])
            with self.service.engine.begin() as connection:
                self.requireTarget(connection, projectId, versionId, stopped)
                if report.get("warnings"):
                    report.update(scopeId=str(uuid4()), confirmed=False)
                    self.saveProgress(connection, projectId, versionId, content=content, blocks=blocks,
                                      parseReport=report, status="needsReview", phase="parse", progress=15)
                    return
                self.saveProgress(connection, projectId, versionId, content=content, blocks=blocks,
                                  parseReport=report, phase="chunk", progress=15)

        chunks = createChunks(versionId, version["name"], content, blocks, stopped)
        with self.service.engine.connect() as connection:
            savedIds = set(connection.execute(select(knowledgeChunks.c.id).where(knowledgeChunks.c.versionId == versionId)).scalars())
        for start in range(0, len(chunks), 32):
            if stopped.is_set():
                raise InterruptedError("资料处理已停止")
            batch = []
            for chunk in chunks[start:start + 32]:
                if chunk["id"] not in savedIds:
                    tokens = lexicalTokens(chunk["searchText"]) if chunk["kind"] == "chunk" else []
                    batch.append({**chunk, "projectId": projectId, "documentId": version["documentId"],
                                  "versionId": versionId, "lexicalTokens": tokens})
            with self.service.engine.begin() as connection:
                self.requireTarget(connection, projectId, versionId, stopped)
                if batch:
                    connection.execute(insert(knowledgeChunks), batch)
                chunkProgress = 30 if version["embeddingConfig"] else 80
                progress = 15 + int(chunkProgress * min(start + 32, len(chunks)) / len(chunks))
                self.saveProgress(connection, projectId, versionId, phase="chunk", progress=progress)

        chunkCount = sum(chunk["kind"] == "chunk" for chunk in chunks)
        if version["embeddingConfig"]:
            self.embedChunks(projectId, versionId, chunkCount, stopped)

        with self.service.engine.begin() as connection:
            self.requireTarget(connection, projectId, versionId, stopped)
            storedCount = connection.execute(select(func.count()).select_from(knowledgeChunks).where(knowledgeChunks.c.versionId == versionId)).scalar_one()
            if storedCount != len(chunks):
                raise ApiError(409, "knowledgeChunkMismatch", "保存片段数量与本版本不一致")
            if version["embeddingConfig"]:
                embeddedCount = connection.execute(select(func.count()).select_from(knowledgeChunks).where(
                    knowledgeChunks.c.versionId == versionId, knowledgeChunks.c.kind == "chunk",
                    knowledgeChunks.c.embedding.is_not(None),
                )).scalar_one()
                if embeddedCount != chunkCount:
                    raise ApiError(409, "knowledgeEmbeddingMismatch", "向量尚未完整保存，旧发布版本继续可用")
            otherCount = connection.execute(select(func.coalesce(func.sum(knowledgeVersions.c.chunkCount), 0)).select_from(
                knowledgeDocuments.join(knowledgeVersions, knowledgeDocuments.c.activeVersionId == knowledgeVersions.c.id),
            ).where(knowledgeDocuments.c.projectId == projectId, knowledgeDocuments.c.disabledAt.is_(None),
                    knowledgeDocuments.c.id != version["documentId"])).scalar_one()
            if chunkCount + otherCount > 20000:
                raise ApiError(409, "knowledgeCapacity", "项目最多发布 20000 个检索片段，旧版本继续可用")
            self.saveProgress(connection, projectId, versionId, status="ready", phase="publish", progress=100, chunkCount=chunkCount)
            connection.execute(update(knowledgeDocuments).where(knowledgeDocuments.c.id == version["documentId"]).values(
                activeVersionId=versionId, updatedAt=func.now(),
            ))
            revision = connection.execute(update(projects).where(projects.c.id == projectId).values(
                knowledgeRevision=projects.c.knowledgeRevision + 1,
            ).returning(projects.c.knowledgeRevision)).scalar_one()
            appendEvent(connection, projectId, "knowledgeChanged", {"documentId": str(version["documentId"]), "knowledgeRevision": revision})

    def embedChunks(self, projectId: UUID, versionId: UUID, chunkCount: int, stopped: Event) -> None:
        while True:
            with self.service.engine.begin() as connection:
                self.requireTarget(connection, projectId, versionId, stopped)
                rows = connection.execute(select(knowledgeChunks.c.id, knowledgeChunks.c.searchText).where(
                    knowledgeChunks.c.projectId == projectId, knowledgeChunks.c.versionId == versionId,
                    knowledgeChunks.c.kind == "chunk", knowledgeChunks.c.embedding.is_(None),
                ).order_by(knowledgeChunks.c.ordinal).limit(16)).mappings().all()
                if not rows:
                    return
                self.saveProgress(connection, projectId, versionId, phase="embed")

            # 调用期间不占数据库连接。只有整批成功且仍是当前目标时，才保存向量与用量。
            texts = [normalizeQuery(row["searchText"]) for row in rows]
            vectors, usage = self.service.embeddings.embed(texts, stopped, attempts=2)
            with self.service.engine.begin() as connection:
                version = self.requireTarget(connection, projectId, versionId, stopped)
                connection.execute(update(knowledgeChunks).where(
                    knowledgeChunks.c.versionId == versionId, knowledgeChunks.c.id == bindparam("chunkId"),
                ).values(embedding=bindparam("vector")),
                    [{"chunkId": row["id"], "vector": vector} for row, vector in zip(rows, vectors, strict=True)])
                count = version["embeddedChunkCount"] + len(rows)
                previous = version["embeddingUsage"]
                totals = {"requests": previous.get("requests", 0) + usage["requests"],
                          "inputTokens": previous.get("inputTokens", 0) + (usage["inputTokens"] or 0),
                          "unreportedRequests": previous.get("unreportedRequests", 0) + (usage["requests"] if usage["inputTokens"] is None else 0)}
                self.saveProgress(connection, projectId, versionId, phase="embed", progress=45 + int(50 * count / chunkCount),
                                  embeddedChunkCount=count, embeddingUsage=totals)

    def finishError(self, projectId: UUID, versionId: UUID, status: str, error: str) -> None:
        with self.service.engine.begin() as connection:
            readProject(connection, projectId, lock=True)
            version = readVersion(connection, projectId, versionId, includeContent=False)
            if version["status"] == "running":
                self.saveProgress(connection, projectId, versionId, status=status, error=error)

    async def execute(self, projectId: UUID, versionId: UUID, stopped: Event) -> None:
        try:
            await asyncio.to_thread(self.build, projectId, versionId, stopped)
        except Exception as error:
            status = "interrupted" if self.closing else "cancelled" if isinstance(error, InterruptedError) else "failed"
            message = str(error) if isinstance(error, (ApiError, InterruptedError)) else "处理失败，请检查原件和数据库后重试"
            try:
                await asyncio.to_thread(self.finishError, projectId, versionId, status, message)
            except Exception:
                logging.getLogger("toonflowApi").error("资料状态暂时无法保存；重启后按 interrupted 恢复")
        finally:
            self.versionId = None

    async def close(self) -> None:
        self.closing = True
        self.stopped.set()
        if self.task:
            # 不取消 to_thread 的等待；底层工作结束后才释放执行槽和连接池。
            await self.task
