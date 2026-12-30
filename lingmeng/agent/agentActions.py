"""Agent 的画布与生成工具适配；业务校验和提交仍由现有服务负责。"""

import asyncio
from uuid import UUID, uuid5

from sqlalchemy import select

from lingmeng.apiErrors import ApiError
from lingmeng.knowledge.retrieval import KnowledgeRetrieval
from lingmeng.agent.agentImages import prepareImage, visualConfig
from lingmeng.agent.agentSchemas import VisualStrategy
from lingmeng.agent.agentInputs import readReference
from lingmeng.agent.agentMemory import AgentMemoryCommand, changeProjectMemory
from lingmeng.canvas.canvas import CanvasService
from lingmeng.config import ApiConfig
from lingmeng.generation.generation import GenerationService
from lingmeng.generation.generationState import terminalStates
from lingmeng.models import assets, commandReceipts
from lingmeng.nodes.audioGenerationNode import AudioGenerationNode
from lingmeng.nodes.audioNode import AudioNode
from lingmeng.nodes.imageGenerationNode import ImageGenerationNode
from lingmeng.nodes.imageNode import ImageNode
from lingmeng.nodes.textNode import TextNode
from lingmeng.nodes.videoGenerationNode import VideoGenerationNode
from lingmeng.nodes.videoNode import VideoNode
from lingmeng.schemas import CanvasCommand, DocumentCommand, GenerationInput


class AgentActions:
    def __init__(self, canvas: CanvasService, generation: GenerationService, config: ApiConfig, knowledge: KnowledgeRetrieval) -> None:
        self.canvas = canvas
        self.generation = generation
        self.config = config
        self.knowledge = knowledge

    def prepare(self, state: dict, name: str, args: dict, callId: str) -> dict:
        if name == "changeProjectMemory":
            request = AgentMemoryCommand.model_validate({**args, "commandId": str(uuid5(UUID(state["runId"]), callId))})
            return {"request": request.model_dump(mode="json")}
        if name == "applyCanvasChanges":
            return self.prepareCanvas(state, args, callId)
        if name == "saveDocument":
            return self.prepareDocument(state, args, callId)
        if name == "generateMedia":
            return self.prepareGeneration(state, args, callId)
        return {}

    def prepareCanvas(self, state: dict, args: dict, callId: str) -> dict:
        changes = args.get("changes")
        if not isinstance(changes, list) or not changes:
            raise ValueError("changes 必须包含画布变更")
        prepared = []
        for index, change in enumerate(changes):
            if not isinstance(change, dict):
                raise ValueError("画布变更格式无效")
            item = dict(change)
            if item.get("type") not in {
                "nodeAdded", "nodeMoved", "nodeRenamed", "nodeConfigUpdated",
                "edgeAdded", "edgeRemoved", "nodeDeleted", "nodeOutputBound",
            }:
                raise ValueError("当前不支持该画布变更")
            if item["type"] == "nodeAdded" and isinstance(item.get("node"), dict):
                item["node"] = dict(item["node"])
                item["node"].setdefault("id", str(uuid5(UUID(state["runId"]), f"{callId}:node:{index}")))
            if item["type"] == "edgeAdded" and isinstance(item.get("edge"), dict):
                item["edge"] = dict(item["edge"])
                item["edge"].setdefault("id", str(uuid5(UUID(state["runId"]), f"{callId}:edge:{index}")))
            prepared.append(item)
        request = CanvasCommand.model_validate({
            "commandId": str(uuid5(UUID(state["runId"]), callId)),
            "expectedRevision": args.get("expectedRevision"),
            "changes": prepared,
        })
        return {"request": request.model_dump(mode="json")}

    def prepareDocument(self, state: dict, args: dict, callId: str) -> dict:
        request = DocumentCommand.model_validate({
            "commandId": str(uuid5(UUID(state["runId"]), callId)),
            "expectedRevision": args.get("expectedRevision"),
            "content": args.get("content"),
        })
        documentId = UUID(args["documentId"])
        canvasId = UUID(state["canvasId"])
        self.canvas.projectForCanvas(canvasId, projectId=UUID(state["projectId"]))
        self.canvas.readDocument(documentId, canvasId=canvasId)
        return {"documentId": str(documentId), "request": request.model_dump(mode="json")}

    def prepareGeneration(self, state: dict, args: dict, callId: str) -> dict:
        return self.generation.previewGeneration(
            self.canvas, UUID(state["projectId"]), UUID(state["canvasId"]), UUID(args["nodeId"]),
            uuid5(UUID(state["runId"]), callId),
        )

    async def commit(self, state: dict, name: str, prepared: dict) -> dict:
        # 停止运行时等待事务结束，调用方随后可以核对命令回执。
        task = asyncio.create_task(asyncio.to_thread(self.execute, state, name, prepared))
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            await asyncio.gather(task, return_exceptions=True)
            raise

    def execute(self, state: dict, name: str, prepared: dict) -> dict:
        if "error" in prepared:
            return {"error": prepared["error"]}
        if name == "changeProjectMemory":
            saved = prepared["request"]
            if "changes" in saved:
                receipt = self.readReceipt(state, prepared)
                if receipt is not None:
                    return receipt
                raise ApiError(409, "memoryProtocolChanged", "项目记忆已切换为 Markdown，请重新读取后保存")
            request = AgentMemoryCommand.model_validate(saved)
            status, body = changeProjectMemory(
                self.canvas.commands, self.config.dataDirectory, UUID(state["projectId"]), request,
                runId=UUID(state["runId"]), inputMessageId=state["inputMessageId"],
            )
            return {"status": status, **body["data"], "message": "项目记忆已保存，请简短说明本次变更"}
        if name == "applyCanvasChanges":
            request = CanvasCommand.model_validate(prepared["request"])
            status, body = self.canvas.changeCanvas(UUID(state["canvasId"]), request, projectId=UUID(state["projectId"]))
            return {"status": status, **body["data"]}
        if name == "saveDocument":
            request = DocumentCommand.model_validate(prepared["request"])
            status, body = self.canvas.changeDocument(UUID(prepared["documentId"]), request, expectedCanvasId=UUID(state["canvasId"]))
            return {"status": status, **body["data"]}
        if name == "generateMedia":
            request = GenerationInput.model_validate(prepared["request"])
            status, body = self.generation.createGeneration(request)
            return {"status": status, **body["data"]}
        raise ValueError("当前不支持该写入工具")

    def readReceipt(self, state: dict, prepared: dict) -> dict | None:
        request = prepared.get("request")
        if not isinstance(request, dict):
            return None
        commandId = request.get("commandId") or request.get("requestId")
        if not commandId:
            return None
        with self.generation.engine.connect() as connection:
            receipt = connection.execute(
                select(commandReceipts).where(
                    commandReceipts.c.scopeKey == f"project:{state['projectId']}",
                    commandReceipts.c.commandId == UUID(commandId),
                )
            ).mappings().first()
            if receipt is None or receipt["response"] is None:
                return None
            return {"status": receipt["httpStatus"], **receipt["response"]["data"]}

    def readJob(self, state: dict, jobId: str) -> dict:
        result = self.generation.readGeneration(UUID(jobId))
        job = result["job"]
        if job["projectId"] != state["projectId"] or job["canvasId"] != state["canvasId"]:
            raise ApiError(404, "resourceNotFound", "任务不属于当前画布")
        return job

    def readJobs(self, state: dict, jobIds: list[str]) -> tuple[list[dict], bool]:
        if not 1 <= len(jobIds) <= 10 or len(set(jobIds)) != len(jobIds):
            raise ValueError("jobIds 必须包含 1 到 10 个不同任务")
        jobs = [self.readJob(state, jobId) for jobId in jobIds]
        ready = all(job["status"] in terminalStates for job in jobs)
        return jobs, ready

    def listModels(self, mediaType: str) -> list[dict]:
        if mediaType not in ("image", "video", "audio"):
            raise ValueError("mediaType 只能是 image、video 或 audio")
        return self.generation.listModels(mediaType)

    def listNodeTypes(self) -> list[dict]:
        types = [
            ("remote-textNode", "文本正文", TextNode),
            ("remote-imageNode", "已有图片素材", ImageNode),
            ("remote-videoNode", "已有视频素材", VideoNode),
            ("remote-audioNode", "已有音频素材", AudioNode),
            ("remote-imageGenerationNode", "配置并生成新图片", ImageGenerationNode),
            ("remote-videoGenerationNode", "配置并生成新视频", VideoGenerationNode),
            ("remote-audioGenerationNode", "配置并生成新音乐", AudioGenerationNode),
        ]
        result = []
        for typeName, purpose, nodeClass in types:
            result.append({
                "type": typeName,
                "purpose": purpose,
                "handles": [handle.model_dump() for handle in nodeClass.handles()],
                "defaultConfig": nodeClass.defaultConfig().model_dump(mode="json", by_alias=True),
            })
        return result

    def readReference(self, state: dict, args: dict, maxBytes: int = 16384) -> dict:
        return readReference(self.generation.engine, UUID(state["runId"]), args, maxBytes)

    def readAsset(self, state: dict, assetId: str, mode: str = "metadata", strategy: VisualStrategy = "detail") -> dict:
        if mode not in {"metadata", "image"}:
            raise ValueError("mode 必须为 metadata 或 image")
        if mode == "image":
            config = visualConfig(self.config, strategy)
            view = prepareImage(self.generation.engine, config, UUID(state["projectId"]), UUID(assetId))
            view["observationStrategy"] = strategy
            return {"imageView": view}
        with self.generation.engine.connect() as connection:
            row = connection.execute(
                select(assets).where(
                    assets.c.id == UUID(assetId),
                    assets.c.projectId == UUID(state["projectId"]),
                )
            ).mappings().first()
            if row is None:
                raise ApiError(404, "resourceNotFound", "资源不属于当前项目")
            return {
                "id": str(row["id"]),
                "mediaType": row["mediaType"],
                "mimeType": row["mimeType"],
                "byteSize": row["byteSize"],
                "width": row["width"],
                "height": row["height"],
                "duration": row["duration"],
            }
