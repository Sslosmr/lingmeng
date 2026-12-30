"""生成任务的 API 业务：固定输入、创建、查询、取消与人工核实。

自动执行及状态转换见 generationExecution；投递记录见 taskOutbox。
HTTP 返回沿用已有回执，所有写操作仍通过 CommandExecutor 防重。
"""

from datetime import datetime
from typing import Literal
from uuid import UUID, uuid4

from fastapi.encoders import jsonable_encoder
from sqlalchemy import func, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.engine import Connection, Engine

from lingmeng.apiErrors import ApiError, required
from lingmeng.media.audioModel import listModels as listAudioModels
from lingmeng.media.audioModel import listSpeechModels, speechConfigVersion, speechConnectionId
from lingmeng.canvas.canvas import CanvasService
from lingmeng.canvas.commandExecutor import CommandExecutor, CommandOutcome
from lingmeng.config import ApiConfig
from lingmeng.generation.generationExecution import finishTerminal, lockJob, saveJob, schedule
from lingmeng.generation.generationState import jobDto, jobProgressFields, terminalStates
from lingmeng.media.imageModel import listModels as listImageModels
from lingmeng.models import assets, audioClips, canvasEdges, canvasNodes, canvases, generationJobs, nodeDocuments, nodeOutputs
from lingmeng.nodes.nodeModels import ImageReference
from lingmeng.nodes.audioGenerationNode import AudioGenerationNode, MusicEditConfig, SpeechConfig
from lingmeng.nodes.definitions import nodeFromRow
from lingmeng.nodes.imageGenerationNode import ImageGenerationNode
from lingmeng.nodes.nodeTypes import CanvasNode
from lingmeng.nodes.textNode import NodeDocument
from lingmeng.nodes.videoGenerationNode import VideoGenerationNode
from lingmeng.generation import taskOutbox as outbox
from lingmeng.schemas import GenerationInput, JobCommand, RedispatchCommand, ResolveCommand
from lingmeng.media.videoModel import listModels as listVideoModels


GenerationMediaType = Literal["image", "video", "audio", "speech"]


class GenerationService:
    """API 复用的业务服务，连接和事务只存在于单次调用内。"""

    def __init__(self, engine: Engine, config: ApiConfig, commands: CommandExecutor) -> None:
        self.engine = engine
        self.config = config
        self.commands = commands

    def readGeneration(self, jobId: UUID) -> dict:
        with self.engine.connect() as connection:
            query = select(generationJobs).where(generationJobs.c.id == jobId)
            job = dict(required(connection.execute(query).mappings().first()))
            return {
                "job": jobDto(job),
                "inputSnapshot": job["inputSnapshot"],
                "dispatch": outbox.readDispatch(connection, job),
            }

    def listModels(self, mediaType: GenerationMediaType) -> list[dict]:
        providers = {"image": listImageModels, "video": listVideoModels, "audio": listAudioModels, "speech": listSpeechModels}
        return providers[mediaType](self.config)

    def previewGeneration(self, canvas: CanvasService, projectId: UUID, canvasId: UUID,
                          nodeId: UUID, requestId: UUID) -> dict:
        snapshot = canvas.readSnapshot(projectId=projectId, canvasId=canvasId)
        nodeKey = str(nodeId)
        node = required(next((item for item in snapshot["nodes"] if item["id"] == nodeKey), None))
        sources = {(edge["sourceNodeId"], edge["sourceHandle"]) for edge in snapshot["edges"] if edge["targetNodeId"] == nodeKey}
        request = GenerationInput.model_validate({
            "requestId": requestId,
            "projectId": projectId,
            "canvasId": canvasId,
            "nodeId": nodeId,
            "expectedCanvasRevision": snapshot["canvas"]["revision"],
            "expectedConfigRevision": node["configRevision"],
            "expectedModelConfigVersion": speechConfigVersion if node["config"].get("mode") == "speech" else self.config.mediaConfigVersion,
            "documentVersions": [{"documentId": item["id"], "revision": item["revision"]} for item in snapshot["documents"]
                                 if (item["nodeId"], "text") in sources],
            "mediaVersions": [{"sourceNodeId": item["nodeId"], "sourceHandle": item["outputKey"], "assetId": item["assetId"]}
                              for item in snapshot["outputs"] if item["outputKey"] in {"image", "video", "audio"}
                              and (item["nodeId"], item["outputKey"]) in sources],
        })
        with self.engine.begin() as connection:
            inputSnapshot = self.prepareInput(connection, request)
        preview = {
            "nodeId": nodeKey,
            "nodeType": inputSnapshot["nodeType"],
            "config": inputSnapshot["config"],
            "finalPrompt": inputSnapshot.get("finalPrompt"),
            "soundPrompt": inputSnapshot.get("soundPrompt"),
            "lyrics": inputSnapshot.get("lyrics"),
            **({"speechText": inputSnapshot["speechText"]} if "speechText" in inputSnapshot else {}),
            "referenceAssetIds": ([inputSnapshot["musicSource"]["assetId"]] if "musicSource" in inputSnapshot
                                  else [item["assetId"] for item in inputSnapshot["mediaReferences"]]),
            "canvasRevision": inputSnapshot["canvasRevision"],
            "configRevision": inputSnapshot["configRevision"],
            "documentVersions": inputSnapshot["documentVersions"],
            "modelConfigVersion": inputSnapshot["modelConfigVersion"],
            "requestId": str(requestId),
            "currentOutput": next((item for item in snapshot["outputs"] if item["nodeId"] == nodeKey), None),
            "price": "未知",
        }
        return {"request": request.model_dump(mode="json", by_alias=True), "preview": preview}

    def readGenerationProgress(self, projectId: UUID, canvasId: UUID, *, jobId: UUID | None = None,
                               nodeId: UUID | None = None, offset: int = 0, limit: int = 20) -> dict:
        query = select(*(generationJobs.c[key] for key in jobProgressFields)).where(
            generationJobs.c.projectId == projectId, generationJobs.c.canvasId == canvasId,
        )
        if nodeId is not None:
            query = query.where(generationJobs.c.nodeId == nodeId)
        with self.engine.connect() as connection:
            if jobId is not None:
                job = required(connection.execute(query.where(generationJobs.c.id == jobId)).mappings().first())
                return {"job": jsonable_encoder(dict(job))}

            required(connection.scalar(select(canvases.c.id).where(canvases.c.id == canvasId, canvases.c.projectId == projectId)))
            if nodeId is not None:
                required(connection.scalar(select(canvasNodes.c.id).where(canvasNodes.c.id == nodeId, canvasNodes.c.canvasId == canvasId)))
            page = connection.execute(query.order_by(generationJobs.c.createdAt.desc(), generationJobs.c.id.desc())
                                      .offset(offset).limit(limit + 1)).mappings().all()
            return {
                "jobs": jsonable_encoder([dict(item) for item in page[:limit]]),
                "nextOffset": offset + limit if len(page) > limit else None,
            }

    def createGeneration(self, request: GenerationInput) -> tuple[int, dict]:
        """先固定输入，再同事务保存任务、活动名额、outbox、事件和回执。"""
        def apply(connection: Connection, project: dict | None) -> CommandOutcome:
            snapshot = self.prepareInput(connection, request)
            nextAction = "prepare" if snapshot["mediaReferences"] else "submit"
            now = connection.scalar(select(func.now()))
            statement = (
                insert(generationJobs)
                .values(
                    id=uuid4(),
                    projectId=request.projectId,
                    canvasId=request.canvasId,
                    nodeId=request.nodeId,
                    providerConnectionId=snapshot["providerConnectionId"],
                    plannedAssetId=uuid4() if "speechText" in snapshot else None,
                    inputSnapshot=snapshot,
                    status="queued",
                    phase="preparing",
                    nextAction=nextAction,
                    nextRunAt=now,
                )
                .returning(generationJobs)
            )
            job = dict(connection.execute(statement).mappings().one())
            statement = (
                update(canvasNodes)
                .where(canvasNodes.c.id == request.nodeId)
                .values(activeJobId=job["id"])
            )
            connection.execute(statement)
            outbox.addOutbox(connection, job)
            payload = {"job": jobDto(job)}
            return CommandOutcome(
                projectId=request.projectId,
                eventType="generationJobUpdated",
                eventPayload=payload,
                responseData={"requestId": request.commandId, **payload},
                httpStatus=202,
            )
        return self.commands.execute(request.projectId, request, "generationCreated", str(request.nodeId), apply)

    def prepareInput(self, connection: Connection, request: GenerationInput) -> dict:
        # 项目已被 CommandExecutor 锁定，继续按画布 → 节点 → 正文顺序取得权威输入。
        query = (
            select(canvases)
            .where(canvases.c.id == request.canvasId, canvases.c.projectId == request.projectId)
            .with_for_update()
        )
        canvas = dict(required(connection.execute(query).mappings().first()))
        query = (
            select(canvasNodes)
            .where(canvasNodes.c.canvasId == request.canvasId)
            .order_by(canvasNodes.c.id)
            .with_for_update()
        )
        nodes: dict[UUID, CanvasNode] = {}
        for row in connection.execute(query).mappings():
            node = nodeFromRow(row)
            nodes[node.id] = node
        node = required(nodes.get(request.nodeId))
        if node.deletedAt is not None:
            raise ApiError(404, "resourceNotFound", "节点不存在")
        if not isinstance(node, (ImageGenerationNode, VideoGenerationNode, AudioGenerationNode)):
            raise ApiError(422, "unsupportedCapability", "当前只支持图片、视频或音乐生成节点")
        if node.activeJobId is not None:
            raise ApiError(409, "activeJobExists", "节点已有未终结任务", jobId=str(node.activeJobId))
        if canvas["revision"] != request.expectedCanvasRevision:
            raise ApiError(409, "canvasRevisionConflict", "生成输入版本已更新", currentRevision=canvas["revision"])
        if node.configRevision != request.expectedConfigRevision:
            raise ApiError(409, "configRevisionConflict", "生成输入版本已更新", currentRevision=node.configRevision)
        modelConfigVersion = speechConfigVersion if isinstance(node.config, SpeechConfig) else self.config.mediaConfigVersion
        if modelConfigVersion != request.expectedModelConfigVersion:
            raise ApiError(
                409, "modelConfigVersionConflict", "生成输入版本已更新",
                currentRevision=modelConfigVersion,
            )
        node.requireModel(self.config)

        query = (
            select(canvasEdges.c.sourceNodeId, canvasEdges.c.sourceHandle)
            .where(canvasEdges.c.canvasId == request.canvasId, canvasEdges.c.targetNodeId == node.id)
        )
        sources = list(connection.execute(query).mappings())
        sourceIds = {source["sourceNodeId"] for source in sources if source["sourceHandle"] == "text"}
        query = (
            select(func.coalesce(func.sum(func.octet_length(nodeDocuments.c.content)), 0))
            .where(nodeDocuments.c.nodeId.in_(sourceIds))
        )
        if connection.scalar(query) > 1048576:
            raise ApiError(413, "payloadTooLarge", "引用正文合计不能超过 1 MiB")
        query = (
            select(nodeDocuments)
            .where(nodeDocuments.c.nodeId.in_(sourceIds))
            .order_by(nodeDocuments.c.id)
            .with_for_update()
        )
        documents = [NodeDocument.model_validate(dict(row)) for row in connection.execute(query).mappings()]
        requestedVersions = {}
        for version in request.documentVersions:
            requestedVersions[version.documentId] = version.revision
        actualDocumentIds = {document.id for document in documents}
        hasDuplicates = len(requestedVersions) != len(request.documentVersions)
        if hasDuplicates or set(requestedVersions) != actualDocumentIds:
            raise ApiError(422, "invalidReference", "documentVersions 必须完整且无重复地覆盖当前文本来源")
        for document in documents:
            if document.revision != requestedVersions[document.id]:
                raise ApiError(
                    409, "documentRevisionConflict", "引用正文已更新",
                    documentId=str(document.id), currentRevision=document.revision,
                )
        if isinstance(node, AudioGenerationNode):
            if isinstance(node.config, MusicEditConfig):
                media = self.readMediaReferences(connection, request, sources)
                if len(media) != 1 or media[0]["mediaType"] != "audio":
                    raise ApiError(422, "invalidReference", "请选择一个由 Flow Music 成功生成的音频")
                asset = media[0]
                clipId = connection.scalar(select(audioClips.c.clipId).where(
                    audioClips.c.projectId == request.projectId, audioClips.c.assetId == asset["id"],
                    audioClips.c.providerConnectionId == self.config.mediaConnectionId, audioClips.c.modelId == "flowmusic",
                ))
                if not clipId:
                    raise ApiError(422, "musicClipRequired", "来源音频没有当前供应商的 Flow Music clip 身份")
                if not asset["duration"]:
                    raise ApiError(422, "invalidReference", "来源音频缺少有效的时长")
                return node.buildMusicEditSnapshot(canvas["revision"], asset, clipId, self.config)
            if request.mediaVersions:
                raise ApiError(422, "unsupportedCapability", "音频生成只接收文本来源")
            return node.buildInputSnapshot(canvas["revision"], documents, self.config)
        media = self.readMediaReferences(connection, request, sources)
        images = [ImageReference(sourceNodeId=row["nodeId"], sourceHandle="image", assetId=row["id"],
                                storageKey=row["storageKey"], mimeType=row["mimeType"], byteSize=row["byteSize"],
                                sha256=row["sha256"], width=row["width"], height=row["height"])
                  for row in media if row["mediaType"] == "image"]
        if isinstance(node, VideoGenerationNode):
            return node.buildInputSnapshot(canvas["revision"], documents, images, self.config,
                                           [row for row in media if row["mediaType"] != "image"])
        if isinstance(node, ImageGenerationNode) and node.config.inpaint is not None:
            inpaint = node.config.inpaint
            if not any(image.sourceNodeId == inpaint.sourceNodeId and image.assetId == inpaint.sourceAssetId for image in images):
                raise ApiError(409, "sourceOutputConflict", "局部重绘的原图已更换或断开，请重新圈选")
            return node.buildInputSnapshot(canvas["revision"], documents, images, self.config,
                                           inpaint.readAssets(connection, request.projectId))
        return node.buildInputSnapshot(canvas["revision"], documents, images, self.config)

    def readMediaReferences(
        self, connection: Connection, request: GenerationInput, sources: list,
    ) -> list[dict]:
        """项目锁和来源节点锁仍在本事务内，输出绑定与版本核对看到同一份数据。"""
        sourceKeys = {(source["sourceNodeId"], source["sourceHandle"]) for source in sources if source["sourceHandle"] in {"image", "video", "audio"}}
        query = (
            select(nodeOutputs.c.nodeId, assets)
            .join(assets, assets.c.id == nodeOutputs.c.assetId)
            .where(
                nodeOutputs.c.nodeId.in_({nodeId for nodeId, _ in sourceKeys}), nodeOutputs.c.canvasId == request.canvasId,
                nodeOutputs.c.projectId == request.projectId, assets.c.projectId == request.projectId,
                nodeOutputs.c.outputKey == assets.c.mediaType,
            )
        )
        media = {(row["nodeId"], row["mediaType"]): dict(row) for row in connection.execute(query).mappings()
                 if (row["nodeId"], row["mediaType"]) in sourceKeys}
        if set(media) != sourceKeys:
            raise ApiError(422, "invalidReference", "参考节点尚无可用素材输出")
        requested = {(version.sourceNodeId, version.sourceHandle): version.assetId for version in request.mediaVersions}
        actual = {key: row["id"] for key, row in media.items()}
        if len(requested) != len(request.mediaVersions) or set(requested) != set(actual):
            raise ApiError(422, "invalidReference", "mediaVersions 必须完整且无重复地覆盖当前媒体来源")
        if requested != actual:
            raise ApiError(409, "mediaVersionConflict", "参考素材已被替换，请使用最新资源重新提交")
        return list(media.values())

    def controlJob(self, jobId: UUID, request: JobCommand, operation: str, *, projectId: UUID | None = None,
                   canvasId: UUID | None = None) -> tuple[int, dict]:
        """处理取消、人工核实和重新投递；三个入口共享命令防重和版本校验。"""
        with self.engine.connect() as connection:
            query = select(generationJobs.c.projectId).where(generationJobs.c.id == jobId)
            if projectId is not None:
                query = query.where(generationJobs.c.projectId == projectId)
            if canvasId is not None:
                query = query.where(generationJobs.c.canvasId == canvasId)
            projectId = required(connection.execute(query).scalar_one_or_none())

        def apply(connection: Connection, project: dict) -> CommandOutcome:
            _, _, job = lockJob(connection, jobId)
            if job["stateVersion"] != request.expectedStateVersion:
                raise ApiError(
                    409, "stateVersionConflict", "任务状态已更新",
                    jobId=str(jobId), currentStateVersion=job["stateVersion"],
                )
            oldState = jobDto(job)
            now = connection.scalar(select(func.now()))
            if operation == "cancel":
                job = self.cancelJob(connection, job, now)
            elif isinstance(request, RedispatchCommand):
                job = self.redispatchJob(connection, job, request, now)
            elif isinstance(request, ResolveCommand):
                job = self.resolveJob(connection, job, request, now)

            association = None
            if isinstance(request, ResolveCommand) and request.action == "bindProviderTask":
                association = "operatorEvidence"
            payload = {
                "job": jobDto(job),
                "audit": {
                    "operation": operation,
                    "before": oldState,
                    "evidence": request.model_dump(mode="json", by_alias=True, exclude={"commandId"}),
                    "association": association,
                },
            }
            data = {"requestId": request.commandId, "job": jobDto(job)}
            return CommandOutcome(
                projectId=projectId,
                eventType="generationJobUpdated",
                eventPayload=payload,
                responseData=data,
                httpStatus=200,
            )

        return self.commands.execute(projectId, request, f"generation{operation.title()}", str(jobId), apply)

    def cancelJob(self, connection: Connection, job: dict, now: datetime) -> dict:
        if job["status"] in terminalStates:
            raise ApiError(409, "invalidJobState", "任务已终结")
        # queued/running 不足以判断是否已调用供应商，必须看持久化提交意图。
        if job["submitIntentAt"] is not None:
            raise ApiError(
                422, "cancellationUnsupported",
                "当前供应商未提供可验证的取消接口，已有提交意图的任务不能本地取消",
            )
        job = finishTerminal(connection, job, "cancelled", cancelRequestedAt=now)
        return job

    def redispatchJob(self, connection: Connection, job: dict, request: RedispatchCommand, now: datetime) -> dict:
        jobId = job["id"]
        leased = job["leaseUntil"] is not None and job["leaseUntil"] > now
        dispatch = required(outbox.lockOutbox(connection, jobId, request.stepVersion))
        if (
            job["status"] in terminalStates
            or job["stepVersion"] != request.stepVersion
            or leased
            or dispatch["publishStatus"] != "blocked"
            or not job["nextAction"]
        ):
            raise ApiError(409, "invalidJobState", "只能重新投递当前无执行租约的阻塞步骤")

        # 只重新发布原步骤，不变更 stepVersion，也不重新创建付费生成。
        outbox.unblockOutbox(connection, dispatch["id"], now)
        job = saveJob(connection, job)
        return job

    def resolveJob(self, connection: Connection, job: dict, request: ResolveCommand, now: datetime) -> dict:
        jobId = job["id"]
        leased = job["leaseUntil"] is not None and job["leaseUntil"] > now
        if request.action != "bindProviderTask" and request.providerTaskId is not None:
            raise ApiError(422, "validationFailed", "只有绑定动作接收 providerTaskId")
        recovery = request.action == "resumeRecovery"
        expectedPhase = "verification"
        if recovery:
            expectedPhase = "recoveryRequired"
        if leased or job["status"] != "waiting" or job["phase"] != expectedPhase:
            raise ApiError(409, "invalidJobState", "任务当前状态不允许此核实动作")

        if request.action == "bindProviderTask":
            if job["providerConnectionId"] == speechConnectionId and "speechText" in job["inputSnapshot"]:
                raise ApiError(422, "unsupportedCapability", "DeepSeek 朗读没有可绑定的远程任务 ID")
            if not request.providerTaskId or (
                job["providerTaskId"] and job["providerTaskId"] != request.providerTaskId
            ):
                raise ApiError(422, "validationFailed", "必须绑定原任务，不能替换已知供应商任务")
            usedQuery = select(generationJobs.c.id).where(
                generationJobs.c.providerConnectionId == job["providerConnectionId"],
                generationJobs.c.providerTaskId == request.providerTaskId,
                generationJobs.c.id != jobId,
            )
            if connection.execute(usedQuery).first():
                raise ApiError(409, "providerTaskConflict", "供应商任务已被其他本地任务采用")

            attempts = dict(job["attempts"])
            attempts["query"] = 0
            acceptedAt = job["providerAcceptedAt"] or now
            job = schedule(
                connection, job, "verify",
                providerTaskId=request.providerTaskId,
                providerAcceptedAt=acceptedAt,
                attempts=attempts,
            )
        elif recovery:
            attempts = dict(job["attempts"])
            attempts["persist"] = 0
            job = schedule(
                connection, job, "persist",
                waitReason=None,
                recoveryAction=None,
                attempts=attempts,
            )
        else:
            if request.action == "confirmNotAccepted" and job["providerTaskId"]:
                raise ApiError(
                    409, "invalidJobState",
                    "已知供应商任务不能确认未受理，应查询或确认其终态",
                )
            status = "failed"
            if request.action == "confirmCancelled":
                status = "cancelled"
            errorCode = "operatorConfirmed"
            if request.action == "confirmNotAccepted":
                errorCode = "notAccepted"
            job = finishTerminal(connection, job, status, errorCode, "受控人工证据确认")
        return job
