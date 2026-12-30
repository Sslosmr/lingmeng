"""画布业务入口与单次命令批次。

CanvasService 只持有进程依赖；CanvasCommandBatch 只存活在一次数据库事务内。
阅读写入链路：changeCanvas → CommandExecutor → batch.apply → 各项操作。
"""

import os
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from uuid import UUID, uuid4

from fastapi.encoders import jsonable_encoder
from sqlalchemy import delete, func, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.exc import IntegrityError

from lingmeng.apiErrors import ApiError, required
from lingmeng.canvas.commandExecutor import CommandExecutor, CommandOutcome, readProject
from lingmeng.config import ApiConfig
from lingmeng.generation.generationState import jobDto
from lingmeng.media.mediaEditing import renderMediaEdit, sourceMediaPath
from lingmeng.models import (
    assets, canvasEdges, canvasNodes, canvases, generationJobs,
    nodeDocuments, nodeOutputs, projectEvents, projects,
)
from lingmeng.nodes.nodeModels import NodeSource
from lingmeng.nodes import definitions
from lingmeng.nodes.audioGenerationNode import AudioGenerationNode
from lingmeng.nodes.definitions import nodeDto, nodeFromRow
from lingmeng.nodes.director3dNode import Director3dNode
from lingmeng.nodes.imageGenerationNode import ImageGenerationNode
from lingmeng.nodes.nodeTypes import CanvasNode, NodeConfig
from lingmeng.nodes.textNode import NodeDocument, TextNode
from lingmeng.nodes.videoGenerationNode import VideoGenerationNode
from lingmeng.schemas import (
    CanvasCommand, CreateInput, DerivationSource, DerivedImagesAdded, DocumentCommand, EdgeAdded, EdgeInput,
    AudioNodeInput, ImageNodeInput, ImageVariationAdded, MediaEditSource, MediaEdited, NodeAdded, NodeConfigUpdated, NodeMoved, NodeOutputBound, NodeRenamed, SceneRenderSource,
    SceneVideoAdded, VideoNodeInput,
)


def projectDto(project: dict) -> dict:
    # DTO 是发送给前端的数据；jsonable_encoder 把 UUID、时间等转成 JSON 可用值。
    return jsonable_encoder({
        "id": project["id"],
        "name": project["name"],
        "createdAt": project["createdAt"],
        "updatedAt": project["updatedAt"],
    })


def canvasDto(canvas: dict) -> dict:
    return jsonable_encoder({
        "id": canvas["id"],
        "projectId": canvas["projectId"],
        "name": canvas["name"],
        "revision": canvas["revision"],
    })


def edgeDto(edge: dict) -> dict:
    return jsonable_encoder({
        "id": edge["id"],
        "sourceNodeId": edge["sourceNodeId"],
        "sourceHandle": edge["sourceHandle"],
        "targetNodeId": edge["targetNodeId"],
        "targetHandle": edge["targetHandle"],
    })


class CanvasService:
    def __init__(self, engine: Engine, commands: CommandExecutor) -> None:
        self.engine = engine
        self.commands = commands
        self.mediaEditLock = Lock()
        self.activeMediaEdit: tuple[UUID, UUID] | None = None

    def listProjects(self) -> list[dict]:
        with self.engine.connect() as connection:
            rows = connection.execute(select(projects).order_by(projects.c.createdAt, projects.c.id)).mappings()
            return [projectDto(dict(row)) for row in rows]

    def requireProject(self, projectId: UUID) -> None:
        with self.engine.connect() as connection:
            readProject(connection, projectId)

    def listCanvases(self, projectId: UUID) -> list[dict]:
        with self.engine.connect() as connection:
            readProject(connection, projectId)
            query = (
                select(canvases)
                .where(canvases.c.projectId == projectId)
                .order_by(canvases.c.createdAt, canvases.c.id)
            )
            return [canvasDto(dict(row)) for row in connection.execute(query).mappings()]

    def readDocument(self, documentId: UUID, *, canvasId: UUID | None = None) -> dict:
        with self.engine.connect() as connection:
            query = (
                select(nodeDocuments)
                .join(canvasNodes)
                .where(nodeDocuments.c.id == documentId, canvasNodes.c.deletedAt.is_(None))
            )
            if canvasId is not None:
                query = query.where(canvasNodes.c.canvasId == canvasId)
            document = NodeDocument.model_validate(dict(required(connection.execute(query).mappings().first())))
            return document.toDto()

    def readEvents(self, projectId: UUID, after: int) -> list[dict]:
        with self.engine.connect() as connection:
            project = readProject(connection, projectId)
            if after > project["eventSequence"]:
                raise ApiError(400, "invalidCursor", "事件游标超过项目当前水位")
            query = (
                select(projectEvents.c.payload)
                .where(projectEvents.c.projectId == projectId, projectEvents.c.sequence > after)
                .order_by(projectEvents.c.sequence)
                .limit(100)
            )
            return list(connection.execute(query).scalars())

    def readCanvasState(self, connection: Connection, canvas: dict) -> dict:
        """读取一张画布及其节点、正文、当前输出和任务。"""
        nodeQuery = (
            select(canvasNodes)
            .where(canvasNodes.c.canvasId == canvas["id"], canvasNodes.c.deletedAt.is_(None))
            .order_by(canvasNodes.c.id)
        )
        nodeRows = connection.execute(nodeQuery).mappings()
        nodeList = [nodeDto(nodeFromRow(row)) for row in nodeRows]

        edgeQuery = (
            select(canvasEdges)
            .where(canvasEdges.c.canvasId == canvas["id"])
            .order_by(canvasEdges.c.id)
        )
        edgeRows = connection.execute(edgeQuery).mappings()
        edgeList = [edgeDto(dict(row)) for row in edgeRows]

        documentQuery = (
            select(nodeDocuments)
            .join(canvasNodes)
            .where(canvasNodes.c.canvasId == canvas["id"], canvasNodes.c.deletedAt.is_(None))
            .order_by(nodeDocuments.c.id)
        )
        documentRows = connection.execute(documentQuery).mappings()
        documentList = [NodeDocument.model_validate(dict(row)).toDto() for row in documentRows]

        outputQuery = (
            select(nodeOutputs, assets.c.mimeType)
            .outerjoin(assets, assets.c.id == nodeOutputs.c.assetId)
            .join(canvasNodes, canvasNodes.c.id == nodeOutputs.c.nodeId)
            .where(canvasNodes.c.canvasId == canvas["id"], canvasNodes.c.deletedAt.is_(None))
        )
        outputRows = connection.execute(outputQuery).mappings()
        outputList = []
        for row in outputRows:
            outputList.append(jsonable_encoder({
                "nodeId": row["nodeId"],
                "outputKey": row["outputKey"],
                "dataType": row["dataType"],
                "documentId": row["documentId"],
                "assetId": row["assetId"],
                "sourceJobId": row["sourceJobId"],
                "mimeType": row["mimeType"],
            }))

        jobQuery = (
            select(generationJobs)
            .where(generationJobs.c.canvasId == canvas["id"])
            .order_by(generationJobs.c.createdAt, generationJobs.c.id)
        )
        jobRows = connection.execute(jobQuery).mappings()
        jobList = [jobDto(dict(row)) for row in jobRows]

        return {
            "canvas": canvasDto(canvas),
            "nodes": nodeList,
            "edges": edgeList,
            "documents": documentList,
            "outputs": outputList,
            "jobs": jobList,
        }

    def readSnapshot(self, projectId: UUID | None = None, canvasId: UUID | None = None) -> dict:
        # 可重复读保证画布内容与事件水位来自同一个数据库快照。
        # 否则客户端可能拿到旧画布，却从较新的事件序号开始订阅，漏掉中间变更。
        with self.engine.connect().execution_options(
            isolation_level="REPEATABLE READ",
            postgresql_readonly=True,
        ) as connection:
            with connection.begin():
                if canvasId is not None:
                    query = select(canvases).where(canvases.c.id == canvasId)
                    if projectId is not None:
                        query = query.where(canvases.c.projectId == projectId)
                    row = connection.execute(query).mappings().first()
                    canvas = dict(required(row))
                    project = readProject(connection, canvas["projectId"])
                    state = self.readCanvasState(connection, canvas)
                    state["projectSequence"] = project["eventSequence"]
                    return state

                project = readProject(connection, projectId)
                query = (
                    select(canvases)
                    .where(canvases.c.projectId == projectId)
                    .order_by(canvases.c.createdAt, canvases.c.id)
                )
                rows = connection.execute(query).mappings()
                canvasList = []
                for row in rows:
                    canvasList.append(self.readCanvasState(connection, dict(row)))
                return {
                    "project": projectDto(project),
                    "projectSequence": project["eventSequence"],
                    "canvases": canvasList,
                }

    def createProject(self, request: CreateInput) -> tuple[int, dict]:
        def apply(connection: Connection, project: dict | None) -> CommandOutcome:
            projectId = uuid4()
            statement = (
                insert(projects)
                .values(id=projectId, name=request.name)
                .returning(projects)
            )
            project = dict(connection.execute(statement).mappings().one())
            projectData = projectDto(project)
            payload = {"project": projectData}
            data = {"commandId": request.commandId, "project": projectData}
            return CommandOutcome(
                projectId=projectId,
                eventType="projectCreated",
                eventPayload=payload,
                responseData=data,
                httpStatus=201,
            )

        return self.commands.execute(None, request, "projectCreated", "local", apply)

    def createCanvas(self, projectId: UUID, request: CreateInput) -> tuple[int, dict]:
        def apply(connection: Connection, project: dict) -> CommandOutcome:
            statement = (
                insert(canvases)
                .values(id=uuid4(), projectId=projectId, name=request.name)
                .returning(canvases)
            )
            canvas = dict(connection.execute(statement).mappings().one())
            canvasData = canvasDto(canvas)
            payload = {"canvas": canvasData}
            data = {"commandId": request.commandId, "canvas": canvasData}
            return CommandOutcome(
                projectId=projectId,
                eventType="canvasCreated",
                eventPayload=payload,
                responseData=data,
                httpStatus=201,
            )

        return self.commands.execute(projectId, request, "canvasCreated", str(projectId), apply)

    def projectForCanvas(self, canvasId: UUID, *, projectId: UUID | None = None) -> UUID:
        with self.engine.connect() as connection:
            query = select(canvases.c.projectId).where(canvases.c.id == canvasId)
            if projectId is not None:
                query = query.where(canvases.c.projectId == projectId)
            return required(connection.execute(query).scalar_one_or_none())

    def changeCanvas(self, canvasId: UUID, request: CanvasCommand, *, projectId: UUID | None = None) -> tuple[int, dict]:
        projectId = self.projectForCanvas(canvasId, projectId=projectId)

        def apply(connection: Connection, project: dict | None) -> CommandOutcome:
            batch = CanvasCommandBatch(connection, projectId, canvasId, request)
            return batch.apply()

        try:
            return self.commands.execute(projectId, request, "canvasChanged", str(canvasId), apply)
        except IntegrityError as error:
            if error.orig.sqlstate == "23505":
                raise ApiError(409, "entityIdConflict", "节点或连线身份已被使用") from None
            raise

    def submitCommand(self, canvasId: UUID, request: CanvasCommand, config: ApiConfig,
                      *, projectId: UUID | None = None) -> tuple[int, dict]:
        change = request.changes[0]
        if isinstance(change, MediaEdited):
            return self.editMedia(canvasId, request, change, config, projectId=projectId)
        return self.changeCanvas(canvasId, request, projectId=projectId)

    def editMedia(self, canvasId: UUID, request: CanvasCommand, edit: MediaEdited, config: ApiConfig,
                  *, projectId: UUID | None = None) -> tuple[int, dict]:
        projectId = self.projectForCanvas(canvasId, projectId=projectId)
        operation = "canvasChanged"
        replay = self.commands.readReceipt(projectId, request, operation, str(canvasId))
        if replay is not None:
            return replay
        # ACT: 本机同一时间处理一个 FFmpeg 请求，保证其他画布读写不等待解码。
        identity = (projectId, request.commandId)
        with self.mediaEditLock:
            if self.activeMediaEdit == identity:
                raise ApiError(409, "mediaEditInProgress", "原媒体处理仍在执行，请稍后核实结果")
            if self.activeMediaEdit is not None:
                raise ApiError(429, "mediaEditBusy", "已有一个媒体处理在运行，请完成后重试")
            self.activeMediaEdit = identity

        published: list[Path] = []
        try:
            replay = self.commands.readReceipt(projectId, request, operation, str(canvasId))
            if replay is not None:
                return replay
            asset = self.readMediaEditSource(projectId, canvasId, request.expectedRevision, edit.source)
            root = (config.dataDirectory / "media").resolve()
            sourcePath = sourceMediaPath(root, asset)
            parent = (root / str(projectId) / "edits").resolve()
            if not parent.is_relative_to(root / str(projectId)):
                raise ApiError(403, "mediaPathDenied", "处理结果存储目录越界")
            parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(prefix="pending", dir=parent) as directory:
                results = renderMediaEdit(config, sourcePath, asset, edit, Path(directory))

                def apply(connection: Connection, project: dict | None) -> CommandOutcome:
                    batch = CanvasCommandBatch(connection, projectId, canvasId, request)
                    canvas = batch.loadState()
                    batch.requireDerivationSource(edit.source)
                    for target, (temporary, metadata) in zip(edit.targets, results, strict=True):
                        assetId = uuid4()
                        path = parent / f"{assetId}{temporary.suffix}"
                        try:
                            os.link(temporary, path)
                        except OSError:
                            raise ApiError(422, "mediaEditStorageFailed", "无法保存处理结果，请检查磁盘空间和素材目录权限") from None
                        published.append(path)
                        connection.execute(insert(assets).values(id=assetId, projectId=projectId, sourceJobId=None,
                                                                 storageKey=path.relative_to(root).as_posix(), **metadata))
                        mediaType = metadata["mediaType"]
                        fields = {"id": target.nodeId, "label": target.label, "position": target.position}
                        node = AudioNodeInput(type="remote-audioNode", **fields) if mediaType == "audio" else VideoNodeInput(type="remote-videoNode", **fields)
                        batch.addNode(NodeAdded(type="nodeAdded", node=node))
                        batch.bindOutput(NodeOutputBound(type="nodeOutputBound", nodeId=target.nodeId, outputKey=mediaType, assetId=assetId))
                    return batch.finish(canvas["revision"])

                return self.commands.execute(projectId, request, operation, str(canvasId), apply)
        except (ApiError, IntegrityError) as error:
            # 明确回滚后清理本次发布的文件；提交结果未知时保留，避免删掉已登记的资源。
            for path in published:
                path.unlink(missing_ok=True)
            if isinstance(error, IntegrityError) and error.orig.sqlstate == "23505":
                raise ApiError(409, "entityIdConflict", "处理结果身份已被使用") from None
            raise
        finally:
            with self.mediaEditLock:
                self.activeMediaEdit = None

    def readMediaEditSource(self, projectId: UUID, canvasId: UUID, revision: int, source: MediaEditSource) -> dict:
        """解码前核对来源，最终提交仍在画布锁内复查。"""
        with self.engine.connect() as connection:
            currentRevision = connection.scalar(select(canvases.c.revision).where(canvases.c.id == canvasId))
            if currentRevision != revision:
                raise ApiError(409, "canvasRevisionConflict", "画布已更新，请重新处理")
            query = select(assets).join(nodeOutputs, nodeOutputs.c.assetId == assets.c.id).join(
                canvasNodes, canvasNodes.c.id == nodeOutputs.c.nodeId,
            ).where(
                assets.c.projectId == projectId, assets.c.id == source.assetId, assets.c.mediaType == source.outputKey,
                nodeOutputs.c.canvasId == canvasId, nodeOutputs.c.projectId == projectId,
                nodeOutputs.c.nodeId == source.nodeId, nodeOutputs.c.outputKey == source.outputKey,
                canvasNodes.c.deletedAt.is_(None),
            )
            row = connection.execute(query).mappings().first()
            if row is None:
                raise ApiError(409, "sourceOutputConflict", "来源素材已变化，请重新选择")
            return dict(row)

    def changeDocument(self, documentId: UUID, request: DocumentCommand, *, expectedCanvasId: UUID | None = None) -> tuple[int, dict]:
        with self.engine.connect() as connection:
            query = (
                select(canvasNodes.c.canvasId)
                .join(nodeDocuments)
                .where(nodeDocuments.c.id == documentId)
            )
            if expectedCanvasId is not None:
                query = query.where(canvasNodes.c.canvasId == expectedCanvasId)
            canvasId = required(connection.execute(query).scalar_one_or_none())
        projectId = self.projectForCanvas(canvasId)

        def apply(connection: Connection, project: dict) -> CommandOutcome:
            # 与画布命令使用相同锁顺序，避免两个请求反向持锁造成死锁。
            canvasQuery = select(canvases.c.id).where(canvases.c.id == canvasId).with_for_update()
            connection.execute(canvasQuery).first()
            nodeQuery = (
                select(canvasNodes)
                .join(nodeDocuments)
                .where(nodeDocuments.c.id == documentId)
                .with_for_update(of=canvasNodes)
            )
            node = nodeFromRow(required(connection.execute(nodeQuery).mappings().first()))
            if node.deletedAt is not None:
                raise ApiError(404, "resourceNotFound", "节点已删除")

            documentQuery = (
                select(nodeDocuments)
                .where(nodeDocuments.c.id == documentId)
                .with_for_update()
            )
            document = NodeDocument.model_validate(dict(required(connection.execute(documentQuery).mappings().first())))
            if document.revision != request.expectedRevision:
                raise ApiError(
                    409, "documentRevisionConflict", "正文已被更新，已保留本地草稿",
                    documentId=str(documentId),
                    expectedRevision=request.expectedRevision,
                    currentRevision=document.revision,
                )
            document.updateContent(request.content)
            statement = (
                update(nodeDocuments)
                .where(nodeDocuments.c.id == documentId)
                .values(
                    content=document.content,
                    revision=document.revision,
                    updatedAt=func.now(),
                )
            )
            connection.execute(statement)
            data = {"commandId": str(request.commandId), "document": document.toDto()}
            return CommandOutcome(
                projectId=projectId,
                eventType="documentUpdated",
                eventPayload={"document": data["document"]},
                responseData=data,
                httpStatus=200,
            )

        return self.commands.execute(projectId, request, "documentUpdated", str(documentId), apply)


class CanvasCommandBatch:
    """一次画布事务的工作状态；不保存到进程单例，也不自行提交事务。"""

    def __init__(self, connection: Connection, projectId: UUID, canvasId: UUID, request: CanvasCommand) -> None:
        self.connection = connection
        self.projectId = projectId
        self.canvasId = canvasId
        self.request = request
        self.nodes: dict[UUID, CanvasNode] = {}
        self.originalConfigs: dict[UUID, NodeConfig] = {}
        self.startConfigVersions: dict[UUID, int] = {}
        self.edges: dict[UUID, dict] = {}
        self.explicitConfigs: set[UUID] = set()
        self.deleted: set[UUID] = set()
        self.changes: list[dict] = []

    def apply(self) -> CommandOutcome:
        canvas = self.loadState()
        for item in self.request.changes:
            if item.type == "nodeAdded":
                self.addNode(item)
            elif item.type == "derivedImagesAdded":
                self.addDerivedImages(item)
            elif item.type == "imageVariationAdded":
                self.addImageVariation(item)
            elif item.type == "sceneVideoAdded":
                self.addSceneVideo(item)
            elif item.type == "nodeMoved":
                self.moveNode(item)
            elif item.type == "nodeRenamed":
                self.renameNode(item)
            elif item.type == "nodeConfigUpdated":
                self.updateConfig(item)
            elif item.type == "nodeDeleted":
                self.deleteNode(item.nodeId)
            elif item.type == "nodeOutputBound":
                self.bindOutput(item)
            elif item.type == "edgeAdded":
                self.addEdge(item)
            elif item.type == "edgeRemoved":
                self.removeEdge(item.edgeId)
            else:
                raise ApiError(422, "unsupportedCapability", "媒体处理须通过画布 HTTP 接口执行")
        self.saveConfigs()
        return self.finish(canvas["revision"])

    def loadState(self) -> dict:
        # CommandExecutor 已锁项目，这里继续按画布 → 节点 UUID 顺序加锁。
        query = (
            select(canvases)
            .where(canvases.c.id == self.canvasId, canvases.c.projectId == self.projectId)
            .with_for_update()
        )
        canvas = dict(required(self.connection.execute(query).mappings().first()))
        if canvas["revision"] != self.request.expectedRevision:
            raise ApiError(
                409, "canvasRevisionConflict", "画布已更新，请处理本地未保存修改",
                canvasId=str(self.canvasId), expectedRevision=self.request.expectedRevision,
                currentRevision=canvas["revision"],
            )
        query = (
            select(canvasNodes)
            .where(canvasNodes.c.canvasId == self.canvasId)
            .order_by(canvasNodes.c.id)
            .with_for_update()
        )
        for row in self.connection.execute(query).mappings():
            node = nodeFromRow(row)
            self.nodes[node.id] = node
            self.originalConfigs[node.id] = node.config.model_copy(deep=True)
            self.startConfigVersions[node.id] = node.configRevision
        query = select(canvasEdges).where(canvasEdges.c.canvasId == self.canvasId)
        for row in self.connection.execute(query).mappings():
            self.edges[row["id"]] = dict(row)
        return canvas

    def getNode(self, nodeId: UUID) -> CanvasNode:
        if nodeId in self.deleted:
            raise ApiError(409, "entityIdConflict", "同一批次不能继续操作已删除节点", nodeId=str(nodeId))
        node = self.nodes.get(nodeId)
        if node is None or node.deletedAt is not None:
            raise ApiError(404, "resourceNotFound", "资源不存在")
        return node

    def sources(self, nodeId: UUID) -> list[NodeSource]:
        connected = []
        for edge in self.edges.values():
            if edge["targetNodeId"] == nodeId:
                connected.append(NodeSource(
                    sourceNodeId=edge["sourceNodeId"], sourceHandle=edge["sourceHandle"], targetHandle=edge["targetHandle"],
                ))
        return connected

    def addNode(self, item: NodeAdded) -> None:
        query = select(canvasNodes.c.id).where(canvasNodes.c.id == item.node.id)
        if self.connection.execute(query).first():
            raise ApiError(409, "entityIdConflict", "节点身份已被使用")
        node = definitions.createNode(item.node, self.canvasId)
        statement = insert(canvasNodes).values(
            id=node.id,
            canvasId=node.canvasId,
            type=node.type,
            label=node.label,
            x=node.position.x,
            y=node.position.y,
            config=node.config.model_dump(mode="json", by_alias=True),
        )
        self.connection.execute(statement)
        self.nodes[node.id] = node
        self.originalConfigs[node.id] = node.config.model_copy(deep=True)
        self.startConfigVersions[node.id] = 1
        change = {"type": "nodeAdded", "node": nodeDto(node)}
        if isinstance(node, TextNode):
            # 正文和文本输出必须与节点一起创建，失败时同事务回滚。
            statement = (
                insert(nodeDocuments)
                .values(id=uuid4(), nodeId=node.id)
                .returning(nodeDocuments)
            )
            document = NodeDocument.model_validate(dict(self.connection.execute(statement).mappings().one()))
            self.connection.execute(insert(nodeOutputs).values(
                nodeId=node.id,
                outputKey="text",
                dataType="text",
                projectId=self.projectId,
                canvasId=self.canvasId,
                documentId=document.id,
            ))
            change["document"] = document.toDto()
        self.changes.append(change)

    def requireSceneRender(self, source: SceneRenderSource) -> None:
        node = self.getNode(source.nodeId)
        if not isinstance(node, Director3dNode):
            raise ApiError(422, "invalidReference", "场景渲染必须来自 3D 导演台")
        if node.configRevision != source.configRevision:
            raise ApiError(409, "sourceConfigConflict", "3D 场景已更新，请重新导出")

    def addSceneVideo(self, item: SceneVideoAdded) -> None:
        self.requireSceneRender(item.source)
        video = item.video
        self.addNode(NodeAdded(type="nodeAdded", node=VideoNodeInput(
            id=video.nodeId, type="remote-videoNode", label=video.label, position=video.position,
        )))
        self.bindOutput(NodeOutputBound(type="nodeOutputBound", nodeId=video.nodeId, outputKey="video", assetId=video.assetId))

    def requireDerivationSource(self, source: DerivationSource | MediaEditSource) -> None:
        node = self.getNode(source.nodeId)
        if not any(handle.type == "source" and handle.id == source.outputKey for handle in node.handles()):
            raise ApiError(422, "invalidReference", "来源节点没有指定的媒体输出")
        query = select(nodeOutputs.c.assetId).where(
            nodeOutputs.c.projectId == self.projectId,
            nodeOutputs.c.canvasId == self.canvasId,
            nodeOutputs.c.nodeId == node.id,
            nodeOutputs.c.outputKey == source.outputKey,
        )
        if self.connection.scalar(query) != source.assetId:
            raise ApiError(409, "sourceOutputConflict", "来源素材已变化，请重新进行派生操作")

    def addImageVariation(self, item: ImageVariationAdded) -> None:
        if item.source.outputKey != "image" or item.node.config is None:
            raise ApiError(422, "validationFailed", "图片生成扩展必须包含图片来源与生成配置")
        self.requireDerivationSource(item.source)
        inpaint = item.node.config.inpaint
        if inpaint is not None:
            if inpaint.sourceNodeId != item.source.nodeId or inpaint.sourceAssetId != item.source.assetId:
                raise ApiError(422, "invalidReference", "重绘来源与连接的原图不一致")
            inpaint.readAssets(self.connection, self.projectId)
        self.addNode(NodeAdded(type="nodeAdded", node=item.node.model_copy(update={"config": None})))
        self.addEdge(EdgeAdded(type="edgeAdded", edge=EdgeInput(
            id=item.edgeId, sourceNodeId=item.source.nodeId, sourceHandle="image",
            targetNodeId=item.node.id, targetHandle="in",
        )))
        self.updateConfig(NodeConfigUpdated(type="nodeConfigUpdated", nodeId=item.node.id,
                                           expectedConfigRevision=1, config=item.node.config))

    def addDerivedImages(self, item: DerivedImagesAdded) -> None:
        """复用单节点规则，整批节点、输出与来源边由外层事务共同提交。"""
        if isinstance(item.source, SceneRenderSource):
            self.requireSceneRender(item.source)
        else:
            self.requireDerivationSource(item.source)

        for image in item.images:
            self.addNode(NodeAdded(type="nodeAdded", node=ImageNodeInput(
                id=image.nodeId, type="remote-imageNode", label=image.label, position=image.position,
            )))
            self.bindOutput(NodeOutputBound(
                type="nodeOutputBound", nodeId=image.nodeId, outputKey="image", assetId=image.assetId,
            ))
            if image.edgeId is not None:
                self.addEdge(EdgeAdded(type="edgeAdded", edge=EdgeInput(
                    id=image.edgeId, sourceNodeId=item.source.nodeId, sourceHandle="image",
                    targetNodeId=image.nodeId, targetHandle="in",
                )))

    def moveNode(self, item: NodeMoved) -> None:
        node = self.getNode(item.nodeId)
        node.position = item.position
        self.saveNodeFields(node)
        self.changes.append({"type": item.type, "nodeId": str(node.id), "position": item.position.model_dump()})

    def renameNode(self, item: NodeRenamed) -> None:
        node = self.getNode(item.nodeId)
        node.label = item.label
        self.saveNodeFields(node)
        self.changes.append({"type": item.type, "nodeId": str(node.id), "label": item.label})

    def updateConfig(self, item: NodeConfigUpdated) -> None:
        node = self.getNode(item.nodeId)
        if node.id in self.explicitConfigs:
            raise ApiError(422, "validationFailed", "同一批次同一节点只能显式更新一次配置")
        if self.startConfigVersions[node.id] != item.expectedConfigRevision:
            raise ApiError(
                409, "configRevisionConflict", "节点配置已更新", nodeId=str(node.id),
                expectedRevision=item.expectedConfigRevision, currentRevision=self.startConfigVersions[node.id],
            )
        definitions.updateConfig(node, item.config, self.sources(node.id))
        self.explicitConfigs.add(node.id)
        self.saveNodeFields(node)

    def deleteNode(self, nodeId: UUID) -> None:
        node = self.getNode(nodeId)
        node.deletedAt = datetime.now(timezone.utc)
        self.deleted.add(nodeId)
        # 只解除画布连线，保留正文、任务及资源；不取消已接受的生成任务。
        for edgeId, edge in list(self.edges.items()):
            if nodeId in (edge["sourceNodeId"], edge["targetNodeId"]):
                self.removeEdge(edgeId)
        self.saveNodeFields(node)
        self.changes.append({"type": "nodeDeleted", "nodeId": str(nodeId)})

    def saveNodeFields(self, node: CanvasNode) -> None:
        statement = (
            update(canvasNodes)
            .where(canvasNodes.c.id == node.id)
            .values(
                label=node.label,
                x=node.position.x,
                y=node.position.y,
                deletedAt=node.deletedAt,
                updatedAt=func.now(),
            )
        )
        self.connection.execute(statement)

    def bindOutput(self, item: NodeOutputBound) -> None:
        node = self.getNode(item.nodeId)
        definitions.requireMediaOutput(node, item.outputKey)
        query = select(assets).where(assets.c.id == item.assetId, assets.c.projectId == self.projectId)
        asset = dict(required(self.connection.execute(query).mappings().first()))
        if asset["mediaType"] != item.outputKey:
            raise ApiError(422, "unsupportedCapability", "输出端口与资源类型不匹配")
        output = {
            "nodeId": node.id,
            "outputKey": item.outputKey,
            "dataType": item.outputKey,
            "documentId": None,
            "assetId": asset["id"],
            "sourceJobId": asset["sourceJobId"],
        }
        statement = (
            insert(nodeOutputs).values(projectId=self.projectId, canvasId=self.canvasId, **output)
            .on_conflict_do_update(
                index_elements=[nodeOutputs.c.nodeId, nodeOutputs.c.outputKey],
                set_={**output, "updatedAt": func.now()},
            )
        )
        self.connection.execute(statement)
        self.changes.append({
            "type": "nodeOutputUpdated", "nodeId": str(node.id),
            "output": jsonable_encoder({**output, "mimeType": asset["mimeType"]}),
        })

    def addEdge(self, item: EdgeAdded) -> None:
        edge = item.edge.model_dump()
        source = self.getNode(item.edge.sourceNodeId)
        target = self.getNode(item.edge.targetNodeId)
        definitions.requireConnection(source, item.edge.sourceHandle, target, item.edge.targetHandle)
        for existing in self.edges.values():
            if (
                existing["sourceNodeId"] == item.edge.sourceNodeId
                and existing["sourceHandle"] == item.edge.sourceHandle
                and existing["targetNodeId"] == item.edge.targetNodeId
                and existing["targetHandle"] == item.edge.targetHandle
            ):
                raise ApiError(409, "edgeExists", "这两个端口已连接")
        query = select(canvasEdges.c.id).where(canvasEdges.c.id == item.edge.id)
        if self.connection.execute(query).first():
            raise ApiError(409, "entityIdConflict", "连线身份已被使用")
        edge["canvasId"] = self.canvasId
        self.connection.execute(insert(canvasEdges).values(**edge))
        self.edges[item.edge.id] = edge
        self.changes.append({"type": "edgeAdded", "edge": edgeDto(edge)})

    def removeEdge(self, edgeId: UUID) -> None:
        required(self.edges.pop(edgeId, None))
        self.connection.execute(delete(canvasEdges).where(canvasEdges.c.id == edgeId))
        self.changes.append({"type": "edgeRemoved", "edgeId": str(edgeId)})

    def saveConfigs(self) -> None:
        # 全批操作完成后修复引用，每个节点的 configRevision 最多推进一次。
        for node in self.nodes.values():
            if node.deletedAt is not None:
                continue
            if isinstance(node, (ImageGenerationNode, VideoGenerationNode, AudioGenerationNode)):
                node.config = node.config.normalizeReferences(self.sources(node.id), repair=True)
            if node.id not in self.explicitConfigs and node.config == self.originalConfigs[node.id]:
                continue
            node.configRevision += 1
            statement = update(canvasNodes).where(canvasNodes.c.id == node.id).values(
                config=node.config.model_dump(mode="json", by_alias=True),
                configRevision=node.configRevision, updatedAt=func.now(),
            )
            self.connection.execute(statement)
            self.changes.append({
                "type": "nodeConfigUpdated", "nodeId": str(node.id),
                "config": definitions.displayConfig(node), "configRevision": node.configRevision,
            })

    def finish(self, baseRevision: int) -> CommandOutcome:
        revision = baseRevision + 1
        statement = (
            update(canvases)
            .where(canvases.c.id == self.canvasId)
            .values(revision=revision, updatedAt=func.now())
        )
        self.connection.execute(statement)
        data = {
            "commandId": str(self.request.commandId), "canvasId": str(self.canvasId),
            "baseRevision": baseRevision, "revision": revision, "changes": self.changes,
        }
        payload = dict(data)
        del payload["commandId"]
        return CommandOutcome(
            projectId=self.projectId,
            eventType="canvasChanged",
            eventPayload=payload,
            responseData=data,
            httpStatus=200,
        )
