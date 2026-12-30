"""供本机 MCP 客户端调用的画布工具。"""

import asyncio
import json
import logging
from base64 import b64decode
from collections.abc import Callable
from functools import partial
from io import BytesIO
from typing import Annotated, Literal
from uuid import UUID

from mcp.server import MCPServer
from mcp.types import CallToolResult, TextContent, ToolAnnotations
from pydantic import Field, StrictInt, ValidationError

from lingmeng.agent.agentInputs import textPage
from lingmeng.apiErrors import ApiError, required
from lingmeng.canvas.assetUpload import createUploadedAsset
from lingmeng.canvas.canvas import CanvasService
from lingmeng.config import ApiConfig
from lingmeng.generation.generation import GenerationMediaType, GenerationService
from lingmeng.nodes.nodeModels import Name, Utf8Text, Version, safeInteger
from lingmeng.schemas import (
    CanvasCommand, Change, CreateInput, DocumentCommand, EdgeAdded, EdgeInput, GenerationInput, JobCommand, NodeAdded, NodeInput,
)


mcpPath = "/mcp/"
pageBytes = 65536
# 二进制经 Base64 和 JSON 封装后仍须低于 MCP SDK 的 4 MiB 请求限制。
inlineAssetBytes = 2 * 1024 * 1024
AssetMimeType = Literal["image/png", "image/jpeg", "image/webp", "video/mp4", "video/webm", "audio/mpeg", "audio/wav", "audio/mp4"]


async def callCanvas(operation: Callable[[], dict | tuple[int, dict]]) -> CallToolResult:
    failed = True
    try:
        response = await asyncio.to_thread(operation)
        result = response[1]["data"] if isinstance(response, tuple) else response
        failed = False
    except ApiError as error:
        result = error.body
    except ValidationError as error:
        result = ApiError(422, "validationFailed", "工具参数无效", fields=[
            {"loc": field["loc"], "message": field["msg"], "type": field["type"]}
            for field in error.errors(include_input=False, include_context=False)
        ]).body
    except Exception as error:
        logging.getLogger("toonflowApi").error("MCP 画布工具执行失败（%s）", type(error).__name__)
        result = ApiError(503, "temporarilyUnavailable", "服务暂时不可用，写操作请用原命令核实").body
    return CallToolResult(
        content=[TextContent(type="text", text=json.dumps(result, ensure_ascii=False, separators=(",", ":")))],
        structured_content=result,
        is_error=failed,
    )


def readCanvas(canvas: CanvasService, projectId: UUID | None, canvasId: UUID | None, documentId: UUID | None,
               offset: int, limit: int | None, expectedRevision: int | None) -> dict:
    if canvasId is not None and projectId is None:
        raise ApiError(422, "validationFailed", "读取画布须指定所属项目")
    if expectedRevision is not None and canvasId is None:
        raise ApiError(422, "validationFailed", "版本条件仅用于读取画布或正文")

    if documentId is not None:
        if canvasId is None or projectId is None:
            raise ApiError(422, "validationFailed", "读取正文须同时指定项目和画布")
        canvas.projectForCanvas(canvasId, projectId=projectId)
        document = canvas.readDocument(documentId, canvasId=canvasId)
        if expectedRevision is not None and expectedRevision != document["revision"]:
            raise ApiError(409, "documentRevisionConflict", "正文版本已变化，请从首页重新读取",
                           currentRevision=document["revision"])
        content = document.pop("content")
        if offset > len(content):
            raise ApiError(422, "validationFailed", "偏移超出正文长度")
        return textPage(document, content, offset, limit or 4000, pageBytes)

    if limit is not None and limit > 50:
        raise ApiError(422, "validationFailed", "列表每页最多读取 50 项")
    end = offset + (limit or 20)
    if projectId is None:
        projects = canvas.listProjects()
        return {"projects": projects[offset:end], "nextOffset": end if len(projects) > end else None}
    if canvasId is None:
        canvases = canvas.listCanvases(projectId)
        return {"canvases": canvases[offset:end], "nextOffset": end if len(canvases) > end else None}

    # ACT: 复用事务一致的完整快照，按页返回必要字段；大画布需要时再下推 SQL 分页。
    snapshot = canvas.readSnapshot(projectId=projectId, canvasId=canvasId)
    revision = snapshot["canvas"]["revision"]
    if expectedRevision is not None and expectedRevision != revision:
        raise ApiError(409, "canvasRevisionConflict", "画布版本已变化，请从首页重新读取", currentRevision=revision)
    documents = {item["nodeId"]: {"id": item["id"], "revision": item["revision"]} for item in snapshot["documents"]}
    nodes = []
    for item in snapshot["nodes"][offset:end]:
        node = {key: item[key] for key in ("id", "type", "label", "position", "handles")}
        if item["id"] in documents:
            node["document"] = documents[item["id"]]
        nodes.append(node)
    return {
        "canvas": snapshot["canvas"], "nodes": nodes, "edges": snapshot["edges"][offset:end],
        "nextOffset": end if max(len(snapshot["nodes"]), len(snapshot["edges"])) > end else None,
    }


def readNodeDetails(canvas: CanvasService, projectId: UUID, canvasId: UUID, nodeId: UUID) -> dict:
    snapshot = canvas.readSnapshot(projectId=projectId, canvasId=canvasId)
    nodeKey = str(nodeId)
    node = required(next((item for item in snapshot["nodes"] if item["id"] == nodeKey), None))
    config = {key: value for key, value in node["config"].items() if key != "prompt"}
    document = next((item for item in snapshot["documents"] if item["nodeId"] == nodeKey), None)
    return {
        "canvas": snapshot["canvas"], "node": {**node, "config": config},
        "document": {"id": document["id"], "revision": document["revision"]} if document else None,
        "outputs": [item for item in snapshot["outputs"] if item["nodeId"] == nodeKey],
        "edges": [item for item in snapshot["edges"] if nodeKey in (item["sourceNodeId"], item["targetNodeId"])],
    }


def applyChanges(canvas: CanvasService, config: ApiConfig, projectId: UUID, canvasId: UUID, commandId: UUID,
                 expectedRevision: int, changes: list[Change]) -> tuple[int, dict]:
    request = CanvasCommand(commandId=commandId, expectedRevision=expectedRevision, changes=changes)
    return canvas.submitCommand(canvasId, request, config, projectId=projectId)


def saveText(canvas: CanvasService, projectId: UUID, canvasId: UUID, documentId: UUID,
             commandId: UUID, expectedRevision: int, content: str) -> dict:
    request = DocumentCommand(commandId=commandId, expectedRevision=expectedRevision, content=content)
    canvas.projectForCanvas(canvasId, projectId=projectId)
    _, response = canvas.changeDocument(documentId, request, expectedCanvasId=canvasId)
    document = response["data"]["document"]
    return {"commandId": str(commandId), "document": {key: document[key] for key in ("id", "nodeId", "format", "revision")}}


def uploadInlineAsset(canvas: CanvasService, config: ApiConfig, projectId: UUID, requestId: UUID,
                      mimeType: AssetMimeType, contentBase64: str) -> tuple[int, dict]:
    if len(contentBase64) > ((inlineAssetBytes + 2) // 3) * 4:
        raise ApiError(413, "payloadTooLarge", "MCP 单个素材不能超过 2 MiB")
    canvas.requireProject(projectId)
    try:
        content = b64decode(contentBase64, validate=True)
    except ValueError:
        raise ApiError(422, "validationFailed", "素材须使用标准 Base64 编码") from None
    if len(content) > inlineAssetBytes:
        raise ApiError(413, "payloadTooLarge", "MCP 单个素材不能超过 2 MiB")
    with BytesIO(content) as source:
        return createUploadedAsset(canvas.commands, config.dataDirectory / "media", projectId, requestId,
                                   source, mimeType, config.mediaProbePath)


def createCanvasMcp(config: ApiConfig, getCanvasService: Callable[[], CanvasService],
                    getGenerationService: Callable[[], GenerationService]) -> MCPServer:
    server = MCPServer("toonflowCanvas", version="0.2.0", instructions=(
        "先用 getCanvas 发现项目与画布，再读取节点端口和版本。"
        "写操作使用独立的 UUID commandId 或 requestId，重试时必须重复原参数和身份。"
        "并发冲突后重新读取目标，确认变更仍适用，再用新请求身份提交。"
        "媒体生成先调用 previewGeneration，向用户展示预览，得到确认后再提交返回的 request。"
    ))
    readHints = ToolAnnotations(readOnlyHint=True, openWorldHint=False)
    addHints = ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=True, openWorldHint=False)
    editHints = ToolAnnotations(readOnlyHint=False, destructiveHint=True, idempotentHint=True, openWorldHint=False)

    @server.tool(annotations=readHints)
    async def getCanvas(
        projectId: UUID | None = None, canvasId: UUID | None = None, documentId: UUID | None = None,
        offset: Annotated[StrictInt, Field(ge=0, le=safeInteger)] = 0,
        limit: Annotated[StrictInt, Field(ge=1, le=16000)] | None = None, expectedRevision: Version | None = None,
    ) -> CallToolResult:
        """无 ID 时列出项目，仅传 projectId 时列出画布。传入 projectId 和 canvasId 读取画布版本、节点、端口和连线。
        再传 documentId 可分页获取 Markdown 正文和正文版本。用 nextOffset 续读，画布或正文续读可带 expectedRevision。
        列表默认 20 项、最多 50 项，正文默认 4000 字符、最多 16000 字符。"""
        return await callCanvas(partial(readCanvas, getCanvasService(), projectId, canvasId, documentId, offset, limit, expectedRevision))

    @server.tool(annotations=readHints)
    async def readNode(projectId: UUID, canvasId: UUID, nodeId: UUID) -> CallToolResult:
        """读取单个节点的可提交配置、配置版本、端口、当前输出与相关连线。文本正文可用 document.id 调用 getCanvas。"""
        return await callCanvas(partial(readNodeDetails, getCanvasService(), projectId, canvasId, nodeId))

    @server.tool(annotations=addHints)
    async def createCanvas(projectId: UUID, commandId: UUID, name: Name) -> CallToolResult:
        """在指定的现有项目中创建空画布，并返回新画布的 ID 和初始版本。"""
        return await callCanvas(partial(getCanvasService().createCanvas, projectId, CreateInput(commandId=commandId, name=name)))

    @server.tool(annotations=addHints)
    async def createNode(projectId: UUID, canvasId: UUID, commandId: UUID, expectedRevision: Version,
                         node: NodeInput) -> CallToolResult:
        """在指定画布创建节点。expectedRevision 使用当前画布版本，node.id 使用新 UUID，其他字段按节点类型填写。
        返回新的画布版本和已创建节点。创建文本节点时随回执返回 document.id 与 document.revision。"""
        change = NodeAdded(type="nodeAdded", node=node)
        return await callCanvas(partial(applyChanges, getCanvasService(), config, projectId, canvasId, commandId, expectedRevision, [change]))

    @server.tool(annotations=addHints)
    async def createEdge(projectId: UUID, canvasId: UUID, commandId: UUID, expectedRevision: Version,
                         edge: EdgeInput) -> CallToolResult:
        """连接同一画布上的两个实际端口。用 getCanvas 返回的节点 ID 和端口 ID，edge.id 使用新 UUID。
        expectedRevision 使用当前画布版本。端口类型、节点归属和重复连线由画布服务校验。"""
        change = EdgeAdded(type="edgeAdded", edge=edge)
        return await callCanvas(partial(applyChanges, getCanvasService(), config, projectId, canvasId, commandId, expectedRevision, [change]))

    @server.tool(annotations=editHints)
    async def applyCanvasChanges(projectId: UUID, canvasId: UUID, commandId: UUID, expectedRevision: Version,
                                 changes: Annotated[list[Change], Field(min_length=1, max_length=100)]) -> CallToolResult:
        """按当前画布版本原子提交一批变更。支持建节点、移动、改名、改配置、删节点、连线、断线和绑定项目素材。
        更新配置前用 readNode 读取完整 config 和 configRevision。删节点会移除其连线，已提交的生成任务继续按原状态执行。
        可单独提交媒体派生变更。mediaEdited 由本机 FFmpeg 执行，其他媒体派生变更接收项目中已有的结果素材 ID。"""
        return await callCanvas(partial(applyChanges, getCanvasService(), config, projectId, canvasId, commandId, expectedRevision, changes))

    @server.tool(annotations=addHints)
    async def uploadAsset(projectId: UUID, requestId: UUID, mimeType: AssetMimeType, contentBase64: str) -> CallToolResult:
        """将标准 Base64 编码的图片、视频或音频上传到项目，单个文件最多 2 MiB。
        返回 asset.id，可用 applyCanvasChanges 的 nodeOutputBound 将其绑定到节点。较大的文件使用现有素材上传接口。"""
        return await callCanvas(partial(uploadInlineAsset, getCanvasService(), config, projectId, requestId, mimeType, contentBase64))

    @server.tool(annotations=editHints)
    async def writeText(projectId: UUID, canvasId: UUID, documentId: UUID, commandId: UUID,
                        expectedRevision: Version, content: Utf8Text) -> CallToolResult:
        """完整替换文本节点的 Markdown 正文。expectedRevision 使用 document.revision，正文上限为 1 MiB。
        返回保存后的正文身份和新版本。编辑已有内容前先用 getCanvas 读取原文。"""
        return await callCanvas(partial(saveText, getCanvasService(), projectId, canvasId, documentId, commandId, expectedRevision, content))

    @server.tool(annotations=readHints)
    async def listGenerationModels(mediaType: GenerationMediaType) -> CallToolResult:
        """列出指定媒体类型已配置的模型及参数能力，用于配置生成节点。"""
        generation = getGenerationService()
        return await callCanvas(lambda: {"models": generation.listModels(mediaType)})

    @server.tool(annotations=readHints)
    async def previewGeneration(projectId: UUID, canvasId: UUID, nodeId: UUID, requestId: UUID) -> CallToolResult:
        """预览生成节点实际使用的输入和版本，返回可提交的 request。请将预览展示给用户确认。requestId 传本轮生成的新 UUID。"""
        return await callCanvas(partial(getGenerationService().previewGeneration, getCanvasService(), projectId, canvasId, nodeId, requestId))

    @server.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=True, idempotentHint=True, openWorldHint=True))
    async def submitGeneration(request: GenerationInput) -> CallToolResult:
        """用户确认后，提交 previewGeneration 原样返回的 request。任务可能产生供应商费用。
        返回生成任务 ID 和当前状态，随后用 getGeneration 查询。输入变化时须重新预览。"""
        return await callCanvas(partial(getGenerationService().createGeneration, request))

    @server.tool(annotations=editHints)
    async def cancelGeneration(projectId: UUID, canvasId: UUID, jobId: UUID, requestId: UUID,
                               expectedStateVersion: Version) -> CallToolResult:
        """取消尚未进入供应商提交阶段的生成任务。用 getGeneration 返回的 stateVersion 作为 expectedStateVersion。"""
        request = JobCommand.model_validate({"requestId": requestId, "expectedStateVersion": expectedStateVersion})
        return await callCanvas(partial(getGenerationService().controlJob, jobId, request, "cancel", projectId=projectId, canvasId=canvasId))

    @server.tool(annotations=readHints)
    async def getGeneration(
        projectId: UUID, canvasId: UUID, jobId: UUID | None = None, nodeId: UUID | None = None,
        offset: Annotated[StrictInt, Field(ge=0, le=safeInteger)] = 0,
        limit: Annotated[StrictInt, Field(ge=1, le=50)] = 20,
    ) -> CallToolResult:
        """读取已提交的生成任务，包括状态、阶段、进度（0 至 100）、结果素材 ID 及失败或待核实原因。
        传 jobId 返回单个任务，省略时按创建时间倒序列出画布任务，可用 nodeId 筛选并用 nextOffset 续读。
        查询返回当前已保存的进度。以 status 为准，succeeded、failed 和 cancelled 是终态。"""
        return await callCanvas(partial(getGenerationService().readGenerationProgress, projectId, canvasId,
                                        jobId=jobId, nodeId=nodeId, offset=offset, limit=limit))

    return server
