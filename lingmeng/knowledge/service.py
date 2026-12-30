"""资料业务入口：原件受理、来源校验、版本查询和停用。执行调度在 indexing.py。"""

import hashlib
import os
import tempfile
from pathlib import Path, PurePath
from uuid import UUID, uuid5

from fastapi.encoders import jsonable_encoder
from sqlalchemy import func, insert, select, update
from sqlalchemy.engine import Connection, Engine

from lingmeng.agent.agentInputs import textPage
from lingmeng.apiErrors import ApiError, required
from lingmeng.canvas.commandExecutor import CommandExecutor, CommandOutcome, readProject
from lingmeng.knowledge.embedding import EmbeddingService, embeddingProfile
from lingmeng.knowledge.parsing import decodeText, documentFileLimit, documentParsers, lineStarts, locator, processingConfigFor
from lingmeng.knowledge.schemas import ConfirmScopeInput, DisableInput, ImportInput, ReindexInput, UploadInput
from lingmeng.models import agentAttachments, canvasNodes, canvases, knowledgeDocuments, knowledgeVersions, nodeDocuments, projects


def versionDto(row: dict) -> dict:
    data = {key: value for key, value in row.items() if key not in {"content", "blocks", "storageKey"}}
    data["channels"] = []
    if row["status"] == "ready":
        data["channels"] = ["bm25", "dense"] if row["embeddingConfig"] == embeddingProfile else ["bm25"]
    return jsonable_encoder(data)


def readDocument(connection: Connection, projectId: UUID, documentId: UUID) -> dict:
    return dict(required(connection.execute(select(knowledgeDocuments).where(
        knowledgeDocuments.c.projectId == projectId, knowledgeDocuments.c.id == documentId,
    )).mappings().first()))


def versionColumns() -> list:
    return [column for column in knowledgeVersions.c if column.name not in {"content", "blocks", "storageKey"}]


def readVersion(connection: Connection, projectId: UUID, versionId: UUID, includeContent: bool = True) -> dict:
    columns = list(knowledgeVersions.c) if includeContent else versionColumns()
    return dict(required(connection.execute(select(*columns).where(
        knowledgeVersions.c.projectId == projectId, knowledgeVersions.c.id == versionId,
    )).mappings().first()))


class KnowledgeService:
    def __init__(self, engine: Engine, commands: CommandExecutor, dataDirectory: Path, embeddings: EmbeddingService) -> None:
        self.engine = engine
        self.commands = commands
        self.directory = (dataDirectory / "knowledge").resolve()
        self.embeddings = embeddings

    def sourcePath(self, storageKey: str) -> Path:
        path = (self.directory / storageKey).resolve()
        if not path.is_relative_to(self.directory) or path == self.directory:
            raise ApiError(422, "invalidKnowledgePath", "资料存储路径无效")
        return path

    def listDocuments(self, projectId: UUID) -> dict:
        with self.engine.connect().execution_options(isolation_level="REPEATABLE READ") as connection:
            project = readProject(connection, projectId)
            documents = connection.execute(select(knowledgeDocuments).where(
                knowledgeDocuments.c.projectId == projectId,
            ).order_by(knowledgeDocuments.c.createdAt.desc())).mappings().all()
            versionIds = {row[key] for row in documents for key in ("latestVersionId", "activeVersionId") if row[key]}
            versions = connection.execute(select(*versionColumns()).where(knowledgeVersions.c.id.in_(versionIds))).mappings()
            versionsById = {row["id"]: versionDto(dict(row)) for row in versions}
            items = [{**jsonable_encoder(dict(row)), "latestVersion": versionsById[row["latestVersionId"]],
                      "activeVersion": versionsById.get(row["activeVersionId"])} for row in documents]
            enabled = [item for item in items if not item["disabledAt"] and item["activeVersion"]]
            missing = [item["id"] for item in enabled if "dense" not in item["activeVersion"]["channels"]]
            channels = ["bm25", "dense"] if len(missing) < len(enabled) else ["bm25"]
            return {"knowledgeRevision": project["knowledgeRevision"], "documents": items, "channels": channels,
                    "embeddingConfigured": self.embeddings.configured, "denseMissingDocumentIds": missing}

    def listSources(self, projectId: UUID) -> dict:
        with self.engine.connect() as connection:
            readProject(connection, projectId)
            documents = connection.execute(select(
                nodeDocuments.c.id, nodeDocuments.c.revision, canvasNodes.c.label, canvases.c.name.label("canvasName"),
            ).select_from(nodeDocuments.join(canvasNodes).join(canvases)).where(
                canvases.c.projectId == projectId, canvasNodes.c.deletedAt.is_(None),
            ).order_by(nodeDocuments.c.updatedAt.desc()).limit(200)).mappings()
            sources = [{"sourceType": "nodeDocument", "sourceId": str(row["id"]), "expectedRevision": row["revision"],
                        "name": f"{row['canvasName']} / {row['label']}"} for row in documents]
            attachments = connection.execute(select(agentAttachments.c.id, agentAttachments.c.name).where(
                agentAttachments.c.projectId == projectId,
            ).order_by(agentAttachments.c.createdAt.desc()).limit(200)).mappings()
            sources.extend({"sourceType": "attachment", "sourceId": str(row["id"]), "name": row["name"]} for row in attachments)
            return {"sources": sources}

    def acceptUpload(self, projectId: UUID, requestId: UUID, name: str, raw: bytes,
                     documentId: UUID | None = None, expectedVersionId: UUID | None = None) -> tuple[int, dict]:
        if not name or len(name) > 200 or "/" in name or "\\" in name or "\x00" in name:
            raise ApiError(422, "invalidKnowledgeName", "资料名称须为 1～200 字符，不能包含路径")
        fileFormat = PurePath(name).suffix.lower().lstrip(".")
        if fileFormat in documentParsers:
            if not raw or len(raw) > documentFileLimit:
                raise ApiError(413, "knowledgeTooLarge", "PDF 或 DOCX 须非空且不超过 20 MiB")
            if fileFormat == "pdf" and not raw.startswith(b"%PDF-"):
                raise ApiError(415, "knowledgePdfSignature", "文件内容不是 PDF")
            if fileFormat == "docx" and not raw.startswith(b"PK\x03\x04"):
                raise ApiError(415, "knowledgeDocxSignature", "请提供未加密的 DOCX 文件")
        elif fileFormat in {"txt", "md"}:
            decodeText(raw)
        else:
            raise ApiError(415, "unsupportedKnowledge", "当前支持 TXT、Markdown、PDF 和 DOCX")
        if bool(documentId) != bool(expectedVersionId):
            raise ApiError(422, "validationFailed", "替换资料须提供当前目标版本")
        request = UploadInput(commandId=requestId, name=name, byteSize=len(raw),
                              sha256=hashlib.sha256(raw).hexdigest(), expectedVersionId=expectedVersionId)

        def apply(connection: Connection, project: dict | None) -> CommandOutcome:
            version = self.createVersion(connection, projectId, requestId, name, fileFormat, raw,
                                         {"type": "upload"}, documentId, expectedVersionId)
            return CommandOutcome(projectId, "knowledgeVersionUpdated", {"version": versionDto(version)},
                                  {"version": versionDto(version)}, 201)

        return self.commands.execute(projectId, request, "knowledgeUploaded", str(documentId or projectId), apply)

    def importSource(self, projectId: UUID, request: ImportInput) -> tuple[int, dict]:
        def apply(connection: Connection, project: dict | None) -> CommandOutcome:
            identity = request.model_dump(mode="json", exclude={"commandId"})
            if request.sourceType == "attachment":
                source = required(connection.execute(select(agentAttachments).where(
                    agentAttachments.c.id == request.sourceId, agentAttachments.c.projectId == projectId,
                )).mappings().first())
                name, fileFormat, content = source["name"], source["format"], source["content"]
            else:
                source = required(connection.execute(select(nodeDocuments, canvasNodes.c.label).select_from(
                    nodeDocuments.join(canvasNodes).join(canvases),
                ).where(nodeDocuments.c.id == request.sourceId, canvases.c.projectId == projectId,
                        canvasNodes.c.deletedAt.is_(None))).mappings().first())
                if source["revision"] != request.expectedRevision:
                    raise ApiError(409, "documentRevisionConflict", "文本节点已更新，请重新选择当前版本")
                name, fileFormat, content = source["label"], "md", source["content"]
                identity["nodeId"] = str(source["nodeId"])
            raw = content.encode("utf-8")
            decodeText(raw)
            version = self.createVersion(connection, projectId, request.commandId, name, fileFormat, raw, identity)
            return CommandOutcome(projectId, "knowledgeVersionUpdated", {"version": versionDto(version)},
                                  {"version": versionDto(version)}, 201)

        return self.commands.execute(projectId, request, "knowledgeImported", str(projectId), apply)

    def createVersion(self, connection: Connection, projectId: UUID, requestId: UUID, name: str,
                      fileFormat: str, raw: bytes, sourceIdentity: dict, documentId: UUID | None = None,
                      expectedVersionId: UUID | None = None) -> dict:
        versionId = uuid5(projectId, f"knowledgeVersion:{requestId}")
        versionNumber = 1
        if documentId:
            document = readDocument(connection, projectId, documentId)
            if document["disabledAt"] is not None:
                raise ApiError(409, "knowledgeDisabled", "已停用资料不能替换，请重新导入")
            if document["latestVersionId"] != expectedVersionId:
                raise ApiError(409, "knowledgeVersionConflict", "资料目标已更新，请重新读取后替换")
            previous = readVersion(connection, projectId, expectedVersionId, includeContent=False)
            versionNumber = previous["versionNumber"] + 1
        else:
            count = connection.execute(select(func.count()).select_from(knowledgeDocuments).where(
                knowledgeDocuments.c.projectId == projectId, knowledgeDocuments.c.disabledAt.is_(None),
            )).scalar_one()
            if count >= 100:
                raise ApiError(409, "knowledgeCapacity", "当前项目最多启用 100 份资料")
            documentId = uuid5(projectId, f"knowledgeDocument:{requestId}")
            connection.execute(insert(knowledgeDocuments).values(
                id=documentId, projectId=projectId, title=name, sourceType=sourceIdentity.get("sourceType", "upload"),
                latestVersionId=versionId,
            ))
        storageKey = f"{projectId}/{versionId}.{fileFormat}"
        path = self.sourcePath(storageKey)
        path.parent.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256(raw).hexdigest()
        # 完整写好后以硬链接独占发布；进程中断只遗留临时文件，不会暴露半份原件。
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent, prefix="knowledge", delete=False) as file:
                temporary = Path(file.name)
                file.write(raw)
                file.flush()
                os.fsync(file.fileno())
            try:
                os.link(temporary, path)
            except FileExistsError:
                if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                    raise ApiError(409, "knowledgeSourceConflict", "原请求对应的资料内容不一致") from None
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        version = dict(connection.execute(insert(knowledgeVersions).values(
            id=versionId, projectId=projectId, documentId=documentId, versionNumber=versionNumber,
            name=name, format=fileFormat, sourceIdentity=sourceIdentity, storageKey=storageKey,
            sha256=digest, byteSize=len(raw), processingConfig=processingConfigFor(fileFormat),
            embeddingConfig=embeddingProfile if self.embeddings.configured else None, status="pending", phase="parse",
        ).returning(knowledgeVersions)).mappings().one())
        connection.execute(update(knowledgeDocuments).where(knowledgeDocuments.c.id == documentId).values(
            latestVersionId=versionId, updatedAt=func.now(),
        ))
        return version

    def reindex(self, projectId: UUID, documentId: UUID, request: ReindexInput) -> tuple[int, dict]:
        def apply(connection: Connection, project: dict | None) -> CommandOutcome:
            if not self.embeddings.configured:
                raise ApiError(503, "embeddingNotConfigured", "请先配置 embeddingApiKey 再升级资料")
            document = readDocument(connection, projectId, documentId)
            if document["latestVersionId"] != request.expectedVersionId or document["disabledAt"]:
                raise ApiError(409, "knowledgeVersionConflict", "资料已更新或停用，请刷新后重试")
            previous = readVersion(connection, projectId, request.expectedVersionId)
            if previous["embeddingConfig"] == embeddingProfile and previous["processingConfig"] == processingConfigFor(previous["format"]):
                raise ApiError(409, "knowledgeConfigUnchanged", "当前目标已采用混合检索配置，请开始或继续处理")
            raw = self.sourcePath(previous["storageKey"]).read_bytes()
            if hashlib.sha256(raw).hexdigest() != previous["sha256"]:
                raise ApiError(409, "knowledgeSourceChanged", "原件内容已改变，请重新上传资料")
            identity = {**previous["sourceIdentity"], "reprocessedFrom": str(previous["id"])}
            version = self.createVersion(connection, projectId, request.commandId, previous["name"], previous["format"],
                                         raw, identity, documentId, request.expectedVersionId)
            result = {"version": versionDto(version)}
            return CommandOutcome(projectId, "knowledgeVersionUpdated", result, result, 201)

        return self.commands.execute(projectId, request, "knowledgeReindexed", str(documentId), apply)

    def confirmScope(self, projectId: UUID, versionId: UUID, request: ConfirmScopeInput) -> tuple[int, dict]:
        def apply(connection: Connection, project: dict | None) -> CommandOutcome:
            version = readVersion(connection, projectId, versionId, includeContent=False)
            document = readDocument(connection, projectId, version["documentId"])
            if document["latestVersionId"] != versionId or document["disabledAt"]:
                raise ApiError(409, "knowledgeObsolete", "资料已替换或停用，请重新读取当前目标")
            report = version["parseReport"]
            if version["status"] != "needsReview" or report.get("scopeId") != str(request.scopeId):
                raise ApiError(409, "knowledgeScopeConflict", "解析范围已变化，请重新查看告警")
            row = connection.execute(update(knowledgeVersions).where(knowledgeVersions.c.id == versionId).values(
                status="pending", phase="chunk", parseReport={**report, "confirmed": True}, updatedAt=func.now(),
            ).returning(*versionColumns())).mappings().one()
            result = {"version": versionDto(dict(row))}
            return CommandOutcome(projectId, "knowledgeVersionUpdated", result, result, 202)

        return self.commands.execute(projectId, request, "knowledgeScopeConfirmed", str(versionId), apply)

    def disable(self, projectId: UUID, documentId: UUID, request: DisableInput) -> tuple[int, dict]:
        def apply(connection: Connection, project: dict | None) -> CommandOutcome:
            document = readDocument(connection, projectId, documentId)
            if project["knowledgeRevision"] != request.expectedKnowledgeRevision or document["latestVersionId"] != request.expectedVersionId:
                raise ApiError(409, "knowledgeVersionConflict", "项目资料已更新，请重新读取后停用")
            if document["disabledAt"] is not None:
                raise ApiError(409, "knowledgeDisabled", "资料已经停用")
            connection.execute(update(knowledgeDocuments).where(knowledgeDocuments.c.id == documentId).values(
                disabledAt=func.now(), updatedAt=func.now(),
            ))
            revision = project["knowledgeRevision"] + 1
            connection.execute(update(projects).where(projects.c.id == projectId).values(knowledgeRevision=revision))
            return CommandOutcome(projectId, "knowledgeChanged", {"documentId": str(documentId), "knowledgeRevision": revision},
                                  {"knowledgeRevision": revision}, 200)

        return self.commands.execute(projectId, request, "knowledgeDisabled", str(documentId), apply)

    def getVersion(self, projectId: UUID, versionId: UUID) -> dict:
        with self.engine.connect() as connection:
            return versionDto(readVersion(connection, projectId, versionId, includeContent=False))

    def readContent(self, projectId: UUID, versionId: UUID, offset: int, limit: int) -> dict:
        with self.engine.connect() as connection:
            version = readVersion(connection, projectId, versionId)
            document = readDocument(connection, projectId, version["documentId"])
        content = version["content"]
        if content is None:
            raise ApiError(409, "knowledgeNotParsed", "该版本尚未完成文本解析")
        if offset > len(content):
            raise ApiError(422, "invalidOffset", "读取位置超出正文")
        page = textPage({"versionId": str(versionId), "title": version["name"], "versionNumber": version["versionNumber"],
                         "isCurrent": document["activeVersionId"] == versionId and document["disabledAt"] is None,
                         "availability": "disabled" if document["disabledAt"] else "available"}, content, offset, limit, 40000)
        page["locator"] = locator(lineStarts(content), offset, page["end"], [], version["blocks"])
        return page
